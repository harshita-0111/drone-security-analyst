---
title: Drone Security Analyst
emoji: 🛰️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
short_description: Drone security agent with YOLO, memory, rules and Q&A
---

# Drone Security Analyst Agent

A docked drone watches a property. The agent reads video + telemetry, tracks people and
vehicles (YOLO11 + ByteTrack), remembers who came and went, raises context-aware alerts,
groups them into incidents with evidence, and answers questions about the day.

Open the app, watch the demo clip, or upload your own drone clip (first 30 s are analysed).
Optional: add a `GEMINI_API_KEY` secret in Space settings for LLM answers and VLM captions.
