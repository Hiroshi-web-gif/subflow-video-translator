# SubFlow Studio — จับ Time Stamp และแปลซับวิดีโอเป็นภาษาไทย (ฟรี 100% ไม่มีโควต้า)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hiroshi-web-gif/subflow-video-translator/blob/main/SubFlow_Colab_Mobile.ipynb)

โปรเจคโอเพนซอร์สสำหรับ **ถอดเสียงพูด (Speech-to-Text)**, **จับซับที่ฝังอยู่บนภาพความเร็วสูง (Hardsub OCR)** และ **ผสานทั้งคู่ (Hybrid)** พร้อมระบบแปลและเกลาซับไตเติลภาษาไทย **2 ขั้นตอน (อ่านบริบทคลิปทั้งหมดก่อน → เกลาสำนวนซับไทยระดับ Netflix/WeTV)** ที่รองรับ **Multi-Model Gemini Auto-Cascade 19 รุ่น (ทั้งรุ่นเสียเงิน Flagship/Pro → รุ่นฟรี Flash/Flash-Lite/Gemma 4)** สลับโมเดลอัตโนมัติทันทีเมื่อติดโควต้า และมี **NLLB-200 ออฟไลน์ 100%** เป็นตัวสำรองสุดท้าย

## ใช้งานบนมือถือทันที (Google Colab · เชื่อมต่อไวใน 3 วินาทีทั้ง CPU & T4 GPU)

1. กดปุ่ม **Open In Colab** ด้านบน — สมุดงานจะเชื่อมต่อเครื่อง **CPU ความเร็วสูงทันทีใน ~3 วินาทีโดยไม่ค้างรอคิว GPU** (และหากคิวว่าง สามารถสลับเป็น **Runtime → Change runtime type → T4 GPU** เพื่อเปิด `CUDA float16` อัตโนมัติได้ตลอดเวลา)
2. รับคีย์ฟรี (ไม่ต้องผูกบัตร) ได้ที่ `https://aistudio.google.com/apikey` แล้วกดรัน **ขั้นตอนที่ 1** (ติดตั้งด่วนพิเศษใน ~15–25 วินาที ครั้งเดียว)
3. วาง `GEMINI_API_KEY` (หรือบันทึกไว้ในไอคอน 🔑 Secrets ของ Colab) แล้วกดรัน **ขั้นตอนที่ 2** เลือกใส่ไฟล์วิดีโอจากคลังมือถือ ลิงก์วิดีโอ/Google Drive/YouTube → ระบบจะอ่านบริบททั้งคลิป เกลาซับไทย ฝังลง `.MP4` และดาวน์โหลดลงมือถือทันที
4. หรือกดรัน **ขั้นตอนที่ 3** เพื่อเปิดหน้าเว็บ **SubFlow Studio** เต็มรูปแบบผ่านลิงก์ `https://*.trycloudflare.com` บนมือถือ

## สถาปัตยกรรมโมเดลฟรี & ระบบสลับโมเดลอัตโนมัติ

| หน้าที่ | โมเดล / เครื่องมือ | จุดเด่น |
| :--- | :--- | :--- |
| วิเคราะห์เนื้อหาในภาพ & จำแนกปกติ / NSFW | **Gemini Vision Multi-Model Cascade 16 รุ่น** (`gemini-4-neon/carbon` → `gemini-3-flash-preview` → `gemini-3.1-flash-lite` → `gemma-4`) + `safetySettings: OFF / BLOCK_NONE` | วิเคราะห์ได้ทั้งรูปภาพและเฟรมวิดีโอ จำแนกระดับเนื้อหา (`Normal` / `Suggestive 15+` / `NSFW 18+` / `Violence`) สรุปฉาก ตัวละคร และส่งแนะสรรพนามไทยเข้าขั้นตอนแปลซับอัตโนมัติ |
| ถอดเสียงพูด + กู้เสียงเบา/เสียงแหบไร้เสียงซ่า | **Noise-Gated Vocal Boost** (`acompressor` + `dynaudnorm`) + **Silero VAD Speech-Island Rescue** + **Faster-Whisper (`auto` → `small` บน GPU / `base` บน CPU)** + **Gemini Audio (`gemini-3.5-transcribe`)** | ตรวจจับฮาร์ดแวร์ GPU/CPU ใน `<0.1 ms` ดันเฉพาะเสียงพูดเบา/เสียงแหบโดยไม่ขยายเสียงซ่าช่วงเงียบ ค้นหาเกาะเสียงพูดที่ตกหล่น 3 ชั้น และตัดปัญหาคำซ้ำท้ายประโยค |
| จับซับฝังภาพ (Hardsub OCR) | **RapidOCR v3 (PP-OCRv4 Mobile ONNX)** + **Tesseract 5.3** | สกัดเฉพาะเส้นตัวอักษรซับ (ไม่สนฉากหลังขยับ เร็วขึ้น 50 เท่า) + **Binary-search ระดับเฟรม** |
| อ่านบริบททั้งคลิป & เกลาซับภาษาไทย | **Fast Gemini Auto-Cascade (`gemini-4-neon/carbon` → `gemini-4-hydrogen` → `gemini-3-flash-preview` → `gemini-3.5/3.1-flash-lite` → `gemma-4`)** + สำรอง **NLLB-200** | อ่านบริบทจากทั้งภาพและเสียงเพื่อกำหนดโทน/สรรพนาม เกลาคำเป็นภาษาพูดไทยธรรมชาติ กู้คืนบรรทัดตกหล่นอัตโนมัติ และแก้สระอำแตก (`ำ`) 100% |
| ตัดบรรทัดคำไทย & ฝังซับลงวิดีโอ | **Thai Syllable-Safe Line Wrapper** + **FFmpeg `libass`** (`Noto Sans Thai` / `Waree`) | ตัดบรรทัดภาษาไทยตามพยางค์/คำเชื่อมอัตโนมัติ ไม่ล้นขอบจอคลิปแนวตั้ง `9:16` / `16:9` รองรับไฟล์ `.MOV` จาก iPhone และกล่องทึบปิดทับซับเดิม |

## การติดตั้ง (บนเครื่องของคุณ)

### 1. ติดตั้งเครื่องมือระบบ
```bash
sudo apt-get update && sudo apt-get install -y \
  ffmpeg tesseract-ocr tesseract-ocr-eng tesseract-ocr-chi-sim \
  tesseract-ocr-chi-tra tesseract-ocr-jpn tesseract-ocr-kor \
  tesseract-ocr-tha tesseract-ocr-rus tesseract-ocr-fra \
  tesseract-ocr-deu tesseract-ocr-spa tesseract-ocr-vie \
  fonts-thai-tlwg fonts-noto-core fonts-noto-cjk
```

### 2. ติดตั้ง Python Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install setuptools wheel
pip install -r requirements.txt
pip install --no-build-isolation -e .
```

### 3. ดาวน์โหลดโมเดลครั้งเดียว (ใช้แบบออฟไลน์ได้ตลอดไป)
```bash
subtranslate models --whisper small --translator nllb-600m
```

## วิธีใช้งาน CLI & Web UI

### 1. เปิด Web UI Studio
```bash
subtranslate serve --host 0.0.0.0 --port 8080
```
- อัปโหลดไฟล์วิดีโอจากเครื่อง (มีแถบแสดงเปอร์เซ็นต์การอัปโหลดสด) หรือวางลิงก์ `.mp4` / ลิงก์ Google Drive สาธารณะ
- ปรับกรอบสแกน **ROI** อัตโนมัติสำหรับคลิปแนวตั้ง `9:16` และแนวนอน `16:9` (หรือลากปรับเองบนหน้าจอวิดีโอ)
- เลือกติ๊ก **“พื้นหลังทึบปิดทับซับเดิมบนภาพ”** เพื่อปิดทับซับภาษาต่างประเทศที่ฝังมาในคลิป

### 2. ใช้งานผ่าน CLI (ไฟล์ / ลิงก์ URL / Inbox / โฟลเดอร์ Batch)
```bash
# จับทั้งเสียงพูด + ซับฝังภาพ และแปลเป็นไทย พร้อมกล่องพื้นหลังทึบปิดทับซับเดิม
subtranslate process video.mp4 --mode hybrid --source-lang auto --target-lang th --opaque-box --burn-video

# ใส่ลิงก์วิดีโอหรือ Google Drive สาธารณะโดยตรง
subtranslate process "https://drive.google.com/file/d/FILE_ID/view" -o ./outputs --burn-video

# ประมวลผลทั้งโฟลเดอร์ (Batch) เฉพาะซับฝังภาพและข้ามไฟล์ที่เสร็จแล้ว
subtranslate process ./videos_folder -o ./outputs --mode ocr --source-lang zh \
  --bilingual --formats srt,vtt,ass,json --skip-existing

# ประมวลผลไฟล์วิดีโอที่อัปโหลดเข้าโฟลเดอร์ inbox อัตโนมัติ
subtranslate inbox --inbox-dir /home/antigravity/upload -o ./data/outputs/inbox --burn-video
```

## การทดสอบอัตโนมัติ
```bash
.venv/bin/pytest -v
```
