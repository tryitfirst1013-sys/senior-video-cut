# 長輩剪片小工具

手機拍的講話影片，自動剪掉停頓和廢話，加上大字幕、會動的字卡和配樂，輸出直式 1080×1920。

- AI 助理請讀 [AGENT.md](AGENT.md)。
- 影片只在執行的那台電腦處理，程式不會上傳影片。
- **測試版**：在 Mac 上測過，還沒在手機的 AI 助理裡測過。
- 配樂由程式合成。字型是 LINE Seed TW，授權見 `font-license.txt`。

```bash
pip install numpy imageio-ffmpeg     # 核心
pip install faster-whisper jieba     # 聽打，裝不起來也能剪
python cut.py check x work           # 自我檢查
python cut.py listen 影片.mp4 work
python cut.py make 影片.mp4 work
```
