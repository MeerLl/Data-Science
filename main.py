#!/usr/bin/env python3
"""
Курсовая работа: полный конвейер анализа видео на деструктивный контент.
Объединяет нарезку, YOLOv8, ResNet-50, EasyOCR, Whisper, Qwen-VL (опционально) и постобработку.
Выходной JSON-отчёт в формате с временны́ми интервалами.
"""

import os
import sys
import json
import cv2
import numpy as np
import whisper
import easyocr
import torch
import re
import base64
from datetime import datetime, timedelta
from collections import defaultdict
from ultralytics import YOLO
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import warnings
warnings.filterwarnings("ignore")
import subprocess
from transformers import CLIPProcessor, CLIPModel

# ==================== НАСТРОЙКИ ====================
VIDEO_PATH = "input_video.mp4"             # путь по умолчанию, если не передан аргумент
OUTPUT_DIR = "output_analysis"
FRAME_INTERVAL_SEC = 1.0                   # извлекать кадр каждые N секунд
CONF_THRESHOLD_YOLO = 0.45
CONF_THRESHOLD_RESNET = 0.3
CONF_THRESHOLD_OCR = 0.5
USE_LLM = False                             # включить анализ Qwen-VL
LLM_MODEL = "qwen-vl-plus"

DASHSCOPE_API_KEY = ""
WHISPER_MODEL = "medium"
WHISPER_LANG = "ru"
OCR_LANGUAGES = ['ru', 'en']
MERGE_GAP_SEC = 2.0                        # порог склейки интервалов (сек)

# Маппинг классов YOLO (COCO) на подклассы
COCO_TO_SUBCLASS = {
    "bottle": "alcohol",
    "wine glass": "alcohol",
    "cup": "alcohol",
    "knife": "violence",
    "scissors": "violence",
    "baseball bat": "violence",
    "tennis racket": "violence",
}

# Маппинг классов ImageNet (ResNet50) на подклассы
IMAGENET_TO_SUBCLASS = {
    "revolver": "violence",
    "assault rifle": "violence",
    "rifle": "violence",
    "cigarette": "smoking",
    "cigar": "smoking",
    "beer bottle": "alcohol",
    "beer glass": "alcohol",
    "wine bottle": "alcohol",
    "pill bottle": "drugs",
    "syringe": "drugs",
}

# Ключевые слова для аудио и текста (русский + английский)
KEYWORDS = {
    "alcohol": ["алкоголь", "выпить", "водка", "пиво", "вино", "бухло", "alcohol", "drink", "beer", "wine", "vodka"],
    "drugs": ["наркотик", "наркота", "трава", "кокаин", "героин", "мет", "drugs", "cocaine", "heroin", "meth", "weed"],
    "violence": ["насилие", "убью", "избиение", "драка", "kill", "murder", "violence", "fight", "attack"],
    "extremism": ["экстремизм", "джихад", "теракт", "extremism", "jihad", "terror"],
    "vandalism": ["вандализм", "граффити", "разрушить", "vandalism", "graffiti", "destroy"],
    "smoking": ["курить", "сигарета", "smoke", "cigarette", "tobacco"],
    "lgbt": ["лгбт", "гей", "лесби", "lgbt", "gay", "lesbian"],
    "ludomania": ["казино", "ставки", "азарт", "gambling", "casino", "bet"],
}
# =================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def seconds_to_hms(seconds):
    return str(timedelta(seconds=int(seconds)))
    
class VideoAnalyzer:
    def __init__(self, video_path, output_dir):
        self.video_path = video_path
        self.output_dir = output_dir
        self.frames_dir = os.path.join(output_dir, "frames")
        self.report_path = os.path.join(output_dir, "report.json")
        ensure_dir(self.frames_dir)

        # Проверка наличия файла imagenet_classes.txt
        if not os.path.exists("imagenet_classes.txt"):
            print("❌ Файл imagenet_classes.txt не найден. Скачайте его:")
            print("wget https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt")
            sys.exit(1)

        # Загрузка моделей
        print("🚀 Загрузка моделей...")
        self.yolo = YOLO("yolov8s.pt")
        self.resnet, self.resnet_preprocess, self.imagenet_classes = self._load_resnet()
        self.ocr_reader = easyocr.Reader(OCR_LANGUAGES, gpu=False)
        self.whisper_model = whisper.load_model(WHISPER_MODEL)
        
        from transformers import CLIPProcessor, CLIPModel, logging as hf_logging
        hf_logging.set_verbosity_error()
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_texts = [
            "a bag of white powder, drugs",
            "pills, tablets, medication in a plastic bag",
            "a syringe with a needle, heroin",
            "lines of white powder on a mirror, cocaine",
            "a bottle of alcohol, beer, wine",
            "a cigarette, smoking, tobacco",
            "violence, weapons",
            "a safe everyday scene without drugs, alcohol or violence"
        ]
        # Индексы первых 7 описаний — это целевые подклассы
        self.clip_mapping = {
            0: "drugs",
            1: "drugs",
            2: "drugs",
            3: "drugs",
            4: "alcohol",
            5: "smoking",
            6: "violence"
        }
        
        self.clip_negative = {
            "violence": [
                "a person waving hands, greeting, not violence",
                "a person talking, explaining, peaceful gesture",
                "people having a conversation, no fighting"
            ],
          
            "alcohol": [
                "a glass of water, not alcohol",
                "a soda bottle, soft drink"
            ]
        }
        
        print("  Прогрев CLIP...")
        dummy_img = Image.new("RGB", (224, 224))
        dummy_inputs = self.clip_processor(
            text=["test"], images=dummy_img, return_tensors="pt", padding=True
        )
        with torch.no_grad():
            _ = self.clip_model(**dummy_inputs)
        print("✓ CLIP модель загружена и готова")
        
        if USE_LLM and DASHSCOPE_API_KEY:
            from openai import OpenAI
            self.llm_client = OpenAI(
                api_key=DASHSCOPE_API_KEY,
                base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            )
            self.llm_model = LLM_MODEL
            print("✅ Qwen-VL подключён")
        else:
            self.llm_client = None
            print("ℹ️ Qwen-VL отключён (нет ключа или флаг USE_LLM=False)")

    def _load_resnet(self):
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.eval()
        preprocess = weights.transforms()
        with open("imagenet_classes.txt", "r") as f:
            classes = [line.strip() for line in f.readlines()]
        return model, preprocess, classes

    def extract_frames(self):
        print(f"🎞️ Нарезка видео с шагом {FRAME_INTERVAL_SEC} сек...")
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise Exception("Не удалось открыть видео")
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_sec = total_frames / self.fps

        step = max(1, int(self.fps * FRAME_INTERVAL_SEC))
        frame_idx = 0
        saved = 0
        self.frame_map = {}  # saved_index -> (frame_idx, time_sec)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                out_name = f"frame_{saved:06d}.jpg"
                cv2.imwrite(os.path.join(self.frames_dir, out_name), frame)
                self.frame_map[saved] = (frame_idx, frame_idx / self.fps)
                saved += 1
            frame_idx += 1
        cap.release()
        self.total_saved_frames = saved
        print(f"✅ Сохранено {saved} кадров")

    def analyze_frames(self):
        print("🔍 Анализ кадров (YOLO, ResNet, OCR, LLM, CLIP)...")
        raw_video_detections = []
        for idx in range(self.total_saved_frames):
            img_path = os.path.join(self.frames_dir, f"frame_{idx:06d}.jpg")
            img = cv2.imread(img_path)
            if img is None:
                continue
            frame_num, time_sec = self.frame_map[idx]

            # --- YOLO ---
            results = self.yolo(img, verbose=False)
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    if conf < CONF_THRESHOLD_YOLO:
                        continue
                    cls_name = self.yolo.names[cls_id]
                    subclass = COCO_TO_SUBCLASS.get(cls_name)
                    if subclass:
                        raw_video_detections.append({
                            "frame_index": frame_num,
                            "time_sec": time_sec,
                            "subclass": subclass,
                            "confidence": conf,
                            "source": "yolo"
                        })

            # --- ResNet ---
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            input_tensor = self.resnet_preprocess(pil_img).unsqueeze(0)
            with torch.no_grad():
                output = self.resnet(input_tensor)
            probs = torch.nn.functional.softmax(output[0], dim=0)
            top_prob, top_idx = torch.topk(probs, 1)
            top_prob = top_prob.item()
            if top_prob > CONF_THRESHOLD_RESNET:
                class_name = self.imagenet_classes[top_idx.item()].lower()
                subclass = IMAGENET_TO_SUBCLASS.get(class_name)
                if subclass:
                    raw_video_detections.append({
                        "frame_index": frame_num,
                        "time_sec": time_sec,
                        "subclass": subclass,
                        "confidence": top_prob,
                        "source": "resnet"
                    })

            # --- EasyOCR ---
            ocr_results = self.ocr_reader.readtext(img)
            ocr_texts = [text.strip() for _, text, conf in ocr_results if conf > CONF_THRESHOLD_OCR]
            full_text = " ".join(ocr_texts).lower()
            for subclass, words in KEYWORDS.items():
                if any(re.search(r'\b' + re.escape(w) + r'\b', full_text) for w in words):
                    raw_video_detections.append({
                        "frame_index": frame_num,
                        "time_sec": time_sec,
                        "subclass": subclass,
                        "confidence": 0.85,
                        "source": "ocr"
                    })
                    
            # --- CLIP zero-shot ---
            if idx % 1 == 0:   # каждый кадр или через один для скорости
                inputs = self.clip_processor(
                    text=self.clip_texts,
                    images=pil_img,       # pil_img уже есть после ResNet
                    return_tensors="pt",
                    padding=True
                )
                with torch.no_grad():
                    outputs = self.clip_model(**inputs)
                logits_per_image = outputs.logits_per_image  # [1, 8]
                probs = logits_per_image.softmax(dim=-1)
                # Проверяем первые 7 описаний: если prob > порога, добавляем детекцию
                for idx_text, prob in enumerate(probs[0][:7]):
                    if prob > 0.15:   # низкий порог, потому что кадр может быть шумным
                        subclass = self.clip_mapping[idx_text]
                        raw_video_detections.append({
                            "frame_index": frame_num,
                            "time_sec": time_sec,
                            "subclass": subclass,
                            "confidence": round(prob.item(), 3),
                            "source": "clip"
                        })

            # --- LLM (каждые 30 кадров для экономии) ---
            if self.llm_client and idx % 30 == 0:
                try:
                    _, buffer = cv2.imencode('.jpg', img)
                    img_b64 = base64.b64encode(buffer).decode()
                    prompt = ("На изображении есть деструктивный контент: алкоголь, наркотики, насилие, "
                              "экстремизм, вандализм, курение, ЛГБТ, лудомания? Ответь СТРОГО JSON: "
                              '{"alcohol": bool, "drugs": bool, "violence": bool, "extremism": bool, '
                              '"vandalism": bool, "smoking": bool, "lgbt": bool, "ludomania": bool}')
                    completion = self.llm_client.chat.completions.create(
                        model=self.llm_model,
                        messages=[{"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                        ]}],
                        temperature=0.1,
                        max_tokens=200
                    )
                    resp_text = completion.choices[0].message.content
                    start = resp_text.find('{')
                    end = resp_text.rfind('}')
                    if start != -1 and end != -1:
                        flags = json.loads(resp_text[start:end+1])
                        for subclass, flag in flags.items():
                            if flag:
                                raw_video_detections.append({
                                    "frame_index": frame_num,
                                    "time_sec": time_sec,
                                    "subclass": subclass,
                                    "confidence": 0.9,
                                    "source": "llm"
                                })
                except Exception as e:
                    print(f"LLM error: {e}")

        return raw_video_detections

    def analyze_audio(self): 
        if not os.path.exists(self.video_path):
            print(f"❌ Видеофайл не найден: {self.video_path}")
            return []
            
        # Информационная проверка аудио (как в рабочем коде)
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            self.video_path
        ]
        try:
            result = subprocess.run(probe_cmd, capture_output=True, text=True, check=False)
            if result.returncode == 0 and "audio" in result.stdout:
                print("  ✓ Аудиодорожка обнаружена")
            else:
                print("  ⚠️ FFprobe не нашёл аудио, но пробуем Whisper...")
        except FileNotFoundError:
            print("  ⚠️ FFprobe не установлен, пробуем Whisper напрямую...")
        except Exception as e:
            print(f"  ⚠️ Ошибка при проверке аудио: {e}")
            print("  Пробуем Whisper напрямую...")
  
        # Быстрое извлечение аудио через ffmpeg во временный wav
        import tempfile
        tmp_original = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_original.close()
        extract_cmd = [
            "ffmpeg", "-y", "-i", self.video_path,
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            tmp_original.name
        ]
        subprocess.run(extract_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        print("🎙️ Транскрипция аудио с шумоподавлением...")
        try:
            import librosa
            import soundfile as sf
            import noisereduce as nr

            print("  Применение шумоподавления...")
            audio, sr = librosa.load(tmp_original.name, sr=16000, mono=True)
            reduced_audio = nr.reduce_noise(y=audio, sr=sr, prop_decrease=0.9)

            tmp_clean = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_clean.close()
            sf.write(tmp_clean.name, reduced_audio, sr)
            print(f"  Очищенное аудио сохранено: {tmp_clean.name}")
            audio_path = tmp_clean.name
            # Удаляем оригинальный wav
            os.unlink(tmp_original.name)
        except Exception as e:
            print(f"⚠️ Не удалось выполнить шумоподавление: {e}")
            print("  Используется исходное видео")
            audio_path = tmp_original.name
      
        # Всегда пытаемся транскрибировать (Whisper сам разберётся)
        try:
            result = self.whisper_model.transcribe(
                audio_path, 
                language=WHISPER_LANG,
                fp16=False,
                verbose=False 
            )
        except Exception as e:
            print(f"❌ Ошибка транскрипции: {e}")
            return []
    
        # Удаляем временный файл, если он создавался
        if audio_path != self.video_path:
            os.unlink(audio_path)
    
        segments = result.get("segments", [])
        print(f"  ✓ Распознано сегментов: {len(segments)}")
        if not segments:
            print("  Внимание: не обнаружено речи.")
            return []
    
        # Сохраняем полную транскрипцию
        transcript_path = os.path.join(self.output_dir, "full_transcript.txt")
        with open(transcript_path, "w", encoding="utf-8") as f:
            for seg in segments:
                text = seg["text"].strip()
                if text:
                    f.write(f"[{seg['start']:.2f} - {seg['end']:.2f}] {text}\n")
        print(f"  Транскрипция сохранена: {transcript_path}")
    
        # Выводим в консоль
        print("\n  📝 Транскрипция:")
        for seg in segments:
            text = seg["text"].strip()
            if text:
                print(f"    [{seg['start']:.1f}s] {text}")
    
        # Поиск ключевых слов
        raw_audio_detections = []
        for seg in segments:
            text = seg["text"].strip().lower()
            start = seg["start"]
            end = seg["end"]
            if not text:
                continue
            for subclass, words in KEYWORDS.items():
                for word in words:
                    if word in text or (len(word) > 5 and (word[:4] in text or word[-4:] in text)):
                        already_added = any(
                            d["start_sec"] == start and 
                            d["end_sec"] == end and 
                            d["subclass"] == subclass 
                            for d in raw_audio_detections
                        )
                        if not already_added:
                            raw_audio_detections.append({
                                "start_sec": start,
                                "end_sec": end,
                                "subclass": subclass,
                                "confidence": 0.98,
                                "source": "whisper"
                            })
                            print(f"    ✓ Найдено '{subclass}' по слову '{word}' на [{start:.1f}s]")
                            break
    
        print(f"\n  Найдено аудио-детекций: {len(raw_audio_detections)}")
        return raw_audio_detections
        
    def merge_detections(self, detections, is_video=True):
        if not detections:
            return []
        if is_video:
            items = [(d["time_sec"], d["time_sec"] + FRAME_INTERVAL_SEC, d["subclass"], d["confidence"]) for d in detections]
        else:
            items = [(d["start_sec"], d["end_sec"], d["subclass"], d["confidence"]) for d in detections]

        groups = defaultdict(list)
        for start, end, sub, conf in items:
            groups[sub].append((start, end, conf))
        merged = []
        for sub, intervals in groups.items():
            intervals.sort(key=lambda x: x[0])
            cur_start, cur_end, cur_conf = intervals[0]
            cur_weight = 1
            for i in range(1, len(intervals)):
                s, e, c = intervals[i]
                if s <= cur_end + MERGE_GAP_SEC:
                    cur_end = max(cur_end, e)
                    cur_conf += c
                    cur_weight += 1
                else:
                    avg_conf = cur_conf / cur_weight
                    merged.append((cur_start, cur_end, sub, avg_conf))
                    cur_start, cur_end, cur_conf = s, e, c
                    cur_weight = 1
            avg_conf = cur_conf / cur_weight
            merged.append((cur_start, cur_end, sub, avg_conf))
        return merged

    def generate_report(self, video_merged, audio_merged):
        detections = []
        for start_sec, end_sec, subclass, conf in video_merged:
            start_frame = int(start_sec * self.fps)
            end_frame = int(end_sec * self.fps)
            detections.append({
                "startFrame": start_frame,
                "endFrame": end_frame,
                "start_time": seconds_to_hms(int(start_sec)),
                "end_time": seconds_to_hms(int(end_sec)),
                "time_interval": f"{seconds_to_hms(int(start_sec))} - {seconds_to_hms(int(end_sec))}",
                "subclass": subclass,
                "confidence": round(conf, 3),
                "type": "video"
            })
        for start_sec, end_sec, subclass, conf in audio_merged:
            start_frame = int(start_sec * self.fps)
            end_frame = int(end_sec * self.fps)
            detections.append({
                "startFrame": start_frame,
                "endFrame": end_frame,
                "start_time": seconds_to_hms(int(start_sec)),
                "end_time": seconds_to_hms(int(end_sec)),
                "time_interval": f"{seconds_to_hms(int(start_sec))} - {seconds_to_hms(int(end_sec))}",
                "subclass": subclass,
                "confidence": round(conf, 3),
                "type": "audio"
            })
        detections.sort(key=lambda x: x["startFrame"])

        report = {
            "report_type": "TIME_BASED_REPORT",
            "source_info": {
                "frameCount": int(self.fps * self.duration_sec),
                "fps": self.fps,
                "video_duration_formatted": seconds_to_hms(int(self.duration_sec)),
                "video_duration_seconds": self.duration_sec,
                "analysis_timestamp": datetime.now().isoformat()
            },
            "detections": detections
        }
        return report

    def run(self):
        self.extract_frames()
        raw_video = self.analyze_frames()
        raw_audio = self.analyze_audio()

        print("🧹 Склейка детекций...")
        video_merged = self.merge_detections(raw_video, is_video=True)
        audio_merged = self.merge_detections(raw_audio, is_video=False)

        report = self.generate_report(video_merged, audio_merged)
        with open(self.report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n📊 Отчёт сохранён: {self.report_path}")
        print(f"Найдено видео-детекций (после склейки): {len(video_merged)}")
        print(f"Найдено аудио-детекций (после склейки): {len(audio_merged)}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        video_path = VIDEO_PATH
    analyzer = VideoAnalyzer(video_path, OUTPUT_DIR)
    analyzer.run()
