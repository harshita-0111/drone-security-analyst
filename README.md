# Drone Security Analyst Agent

frame (caption + telemetry) -> perception -> entity memory -> rules -> SQLite index -> dashboard / Q&A

    python scripts/run_sim.py                 # simulated day in the terminal
    python scripts/run_video.py               # real clips: YOLO11 + ByteTrack (needs ultralytics, opencv)
    python scripts/build_demo.py              # merge sim day + cached clip tracks -> data/demo.db
    streamlit run app/streamlit_app.py        # dashboard
    pytest -q                                 # behaviour tests

Optional: export GEMINI_API_KEY=... for VLM keyframe captions and LLM answers.
