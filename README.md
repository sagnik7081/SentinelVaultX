<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=220&section=header&text=SentinelVaultX&fontSize=62&fontColor=ffffff&animation=twinkling&fontAlignY=36&desc=Face%20Verification%20for%20ATM-Style%20Access%20Control&descSize=18&descAlignY=58" width="100%"/>

<img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&weight=600&size=24&duration=2800&pause=800&color=FF6B35&center=true&vCenter=true&width=760&lines=📷+Capture+a+face+from+the+webcam;🧠+Turn+it+into+a+512-d+embedding;📐+Compare+with+cosine+distance+(threshold+0.5);🚨+Unknown+face?+Alert+the+admin+instantly;📱+SMS+via+Twilio+%7C+📧+Email+via+Gmail;🎛️+Approve+or+ban+from+the+dashboard" alt="Typing SVG" />

<br/>

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://sqlite.org)
[![InsightFace](https://img.shields.io/badge/InsightFace-ArcFace-FF6B35?style=for-the-badge)](https://github.com/deepinsight/insightface)
[![Twilio](https://img.shields.io/badge/Twilio-F22F46?style=for-the-badge&logo=twilio&logoColor=white)](https://twilio.com)

![Stars](https://img.shields.io/github/stars/sagnik7081/SentinelVaultX?style=social)
![Forks](https://img.shields.io/github/forks/sagnik7081/SentinelVaultX?style=social)
![Views](https://komarev.com/ghpvc/?username=sagnik7081-sentinelvaultx&label=Views&color=ff6b35&style=flat)

<p align="center">
  <strong>🚨 A face-verification prototype for ATM-style access control: it recognizes the enrolled user, flags everyone else, and alerts an admin by SMS and email. 🛡️</strong>
</p>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">

</div>

<br/>

## 🎯 At a Glance

<div align="center">

| 🧪 Held-out test | 🌍 Impostors | ✅ False rejects | 🚫 False accepts | ⏱️ Speed |
|:---:|:---:|:---:|:---:|:---:|
| **140** frames | **1,000** LFW images | **0 / 140** | **0 / 1,000** | **~1.3 s** / image (CPU) |

</div>

<br/>

## ✨ Features

| | Feature | Description |
|:-:|:--------|:------------|
| 📸 | **Face verification** | InsightFace `buffalo_l` (ArcFace-based) embeddings with cosine-distance matching, threshold 0.5 |
| 🎛️ | **Admin dashboard** | Flask dashboard with session login to approve or ban flagged faces |
| 🚨 | **Instant alerts** | SMS through Twilio and email through Gmail SMTP when an unrecognized face appears |
| 🔌 | **JSON API** | Endpoints for detection registration, status polling and admin actions |
| 🗄️ | **Storage** | SQLite for admin accounts and face records |
| 📊 | **Evaluation** | Held-out evaluation script with false-accept and false-reject rates |
| 🎥 | **Capture tool** | Webcam capture script with MTCNN face cropping for building a dataset |

<br/>

## 🔄 How It Works

<div align="center">

```mermaid
graph LR
    A[📷 Webcam frame] --> B[🧠 InsightFace detects face]
    B --> C[🔢 512-d embedding]
    C --> D{📐 Cosine distance < 0.5?}
    D -->|✅ Yes| E[🟢 Recognized]
    D -->|❌ No| F[🔴 Unauthorized]
    F --> G[📱 SMS + 📧 Email alert]
    G --> H[🎛️ Admin approves or bans]

    style E fill:#10b981,stroke:#059669,color:#fff
    style F fill:#ef4444,stroke:#dc2626,color:#fff
    style H fill:#f59e0b,stroke:#d97706,color:#fff
```

</div>

<div align="center">
<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">
</div>

<br/>

## 📊 Evaluation

<div align="center">

| Metric | Result |
|:------:|:-------|
| 🧪 **Enrolled-user test** | 140 held-out frames (not used for enrollment) |
| 🌍 **Impostor test** | 1,000 images from LFW |
| ✅ **False rejects** | 0 / 140 at threshold 0.5 |
| 🚫 **False accepts** | 0 / 1,000 at threshold 0.5 |
| ⚖️ **Equal error rate** | 0% (threshold sweep 0.30 to 0.70 showed zero errors) |
| ⏱️ **Latency** | ~1.3 s per image on CPU (detect + embed) |

</div>

<details>
<summary><b>🔬 Reproduce the evaluation</b> (click to expand)</summary>

<br/>

```bash
python eval_sentinelvaultx.py --authorized dataset/authorized --impostors dataset/unauthorized --max-impostors 1000 --enroll-step 5 --test-step 3 --ctx-id -1
```

The script writes `eval_results.csv` and `eval_distances.npz`.

</details>

<details>
<summary><b>⚠️ Limitations</b> (click to expand)</summary>

<br/>

- 🎞️ Enrollment and test frames come from the same recording, and the impostors are press photos (LFW), so real-world webcam results may be somewhat worse.
- 👤 Single-user enrollment, and no liveness detection, so a printed photo could be accepted.
- 🐢 About 1.3 s per frame on CPU; a GPU is needed for smooth live video.
- 🔒 The dataset contains biometric data and is not included in this repository.

</details>

<br/>

## 🏗️ Tech Stack

<div align="center">

[![Python](https://skillicons.dev/icons?i=python)](https://python.org)
[![Flask](https://skillicons.dev/icons?i=flask)](https://flask.palletsprojects.com)
[![OpenCV](https://skillicons.dev/icons?i=opencv)](https://opencv.org)
[![SQLite](https://skillicons.dev/icons?i=sqlite)](https://sqlite.org)
[![HTML](https://skillicons.dev/icons?i=html)](https://developer.mozilla.org/en-US/docs/Web/HTML)
[![CSS](https://skillicons.dev/icons?i=css)](https://developer.mozilla.org/en-US/docs/Web/CSS)
[![JS](https://skillicons.dev/icons?i=js)](https://developer.mozilla.org/en-US/docs/Web/JavaScript)

| Area | Tools |
|:----:|:------|
| 🤖 **AI and recognition** | InsightFace `buffalo_l`, ArcFace-based embeddings, MTCNN (capture tool) |
| 🌐 **Web and backend** | Flask, SQLite, JSON API, session login |
| 📱 **Communication** | Twilio SMS, Gmail SMTP |
| 🧪 **Evaluation** | NumPy, FAR/FRR threshold sweep, EER |

</div>

<br/>

## 📁 Project Structure

```
🛡️ SentinelVaultX/
│
├── 🎛️ app.py                    # Flask admin dashboard
├── 👁️ detect.py                 # Live webcam detection and recognition
├── 📢 alerts.py                 # Email and SMS alerts
├── 🖼️ preprocess.py             # Resize and copy face images
├── 🧠 create_embeddings.py      # Generate InsightFace embeddings
├── 📷 capture_image.py          # Webcam capture tool (MTCNN face cropping)
├── 🧪 eval_sentinelvaultx.py    # Held-out evaluation script
│
├── 🎨 templates/                # login.html, dashboard.html
├── 💄 static/                   # style.css, dashboard.js
│
├── 📋 requirements.txt
└── 📖 README.md
```

> 🔒 Kept local and not in the repo: `dataset/`, `processed_dataset/`, `embeddings.npz`, the SQLite database and `.env`.

<div align="center">
<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">
</div>

<br/>

## ⚙️ Setup

### 1️⃣ Clone and install 📦

```bash
git clone https://github.com/sagnik7081/SentinelVaultX
cd SentinelVaultX

python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
```

### 2️⃣ Configure credentials 🔑

Create a `.env` file in the project root:

```env
EMAIL_SENDER=your-email@gmail.com
EMAIL_PASSWORD=your-app-password
TWILIO_ACCOUNT_SID=your-sid
TWILIO_AUTH_TOKEN=your-token
TWILIO_PHONE_NUMBER=+1234567890
```

### 3️⃣ Enroll and run 🚀

Add your own photos to `dataset/authorized/<your-name>/`, then:

```bash
python preprocess.py          # 🖼️ resize images
python create_embeddings.py   # 🧠 build embeddings.npz
python app.py                 # 🎛️ admin dashboard
python detect.py              # 👁️ live detection (second terminal)
```

<br/>

## 👥 Team

<div align="center">

| | |
|:-:|:-:|
| <a href="https://github.com/sagnik7081"><img src="https://github.com/sagnik7081.png" width="100"/><br/><sub><b>🧑‍💻 Sagnik Ghosh</b></sub></a> | <a href="https://github.com/Shaurya-2004"><img src="https://github.com/Shaurya-2004.png" width="100"/><br/><sub><b>🧑‍💻 Shaurya-2004</b></sub></a> |

</div>

<br/>

## 🚀 Roadmap

| Status | Feature |
|:------:|:--------|
| 🔲 | 👥 Multi-user enrollment and group authentication |
| 🔲 | 🕵️ Liveness detection against photo spoofing |
| 🔲 | ⚡ GPU inference for real-time frame rates |
| 🔲 | ⏳ Alert cooldown and rate limiting |
| 🔲 | 🐳 Docker containerization |

<br/>

<div align="center">

### 💬 Questions or ideas? Open an issue or reach out! 🤝

[![GitHub](https://img.shields.io/badge/GitHub-sagnik7081-181717?style=for-the-badge&logo=github)](https://github.com/sagnik7081)

<br/>

**⭐ If this project helped you, consider giving it a star! ⭐**

<img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&size=16&duration=3000&pause=1000&color=FF6B35&center=true&vCenter=true&width=500&lines=Thanks+for+visiting!+👋;Built+with+Python+%26+Flask+🐍;Stay+secure!+🔐" alt="Footer typing" />

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=120&section=footer&animation=twinkling" width="100%"/>

</div>
