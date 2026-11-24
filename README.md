# Screen Tracker V2 scaffold
# Project Overview

This project is an educational computer vision prototype developed to explore real-time object detection, motion tracking, and prediction algorithms. The primary goal of this project is to gain practical experience in software development, artificial intelligence (AI), and computer vision concepts through hands-on experimentation in a controlled testing environment.

## System Architecture
<img width="1311" height="550" alt="System architecture" src="https://github.com/user-attachments/assets/e0d2bc6f-a293-45ef-8f05-e67f8d62b980" />


## Platform

- **Programming Language:** Python
- **Development Environment:** Visual Studio Code (VS Code)
- **Primary Library:** OpenCV
- **Version Control:** Git (if applicable)

## Project Purpose

The software processes video frames to detect motion, identify Regions of Interest (ROIs), track moving objects, and make short-term predictions about their future positions. These features are designed to demonstrate fundamental computer vision and AI concepts while improving programming and algorithm development skills.

## AI and Prediction

The project incorporates AI-inspired prediction techniques to estimate the future movement of detected objects based on previous observations. These prediction algorithms are intended for experimentation and learning rather than perfect accuracy, allowing different approaches to be tested and evaluated.

## Project Structure

The codebase is organized into separate modules, each responsible for a specific task, including:

- Motion detection
- ROI (Region of Interest) detection
- Object tracking
- Movement prediction
- Debugging and visualization

This modular structure improves readability, maintainability, and future expansion of the project.

## Current Detection and Dodge Flow

The capture loop in `ui/main_window.py` uses `tracking/player_tracker.py` to locate the green player circle near its health bar and draws a yellow bounding box. It tracks the green marker between direct detections. The UI's Left/Top controls reposition the capture region.

`tracking/roi_detector.py` retains the raw frame-difference mask for diagnostics, then intersects it with the game's saturated magenta projectile color range and filters compact, elongated components. `tracking/roi_manager.py` associates those candidates by their observed centers and preserves track IDs briefly through missed frames. An amber box marks an uncertain candidate; a thick, unfilled blue box marks a candidate whose recent positions have consistent, sufficiently fast motion. A red line is shown only for a confirmed track and is extrapolated from a multi-frame linear fit. Its displayed and tested horizon is four times the original 0.45 seconds; this changes the prediction distance, not measured projectile speed. The debug panel separates raw motion regions, color-motion candidates, confirmed bullets, and active tracks. These color and motion heuristics are specific to the supplied game's visible projectile palette and are not a general projectile classifier.

`tracking/threat_geometry.py` tests the extended prediction segments against the yellow player box with a safety margin; the first confirmed threat triggers a dodge on that frame. `tracking/dodge_planner.py` evaluates all four directions against detected prediction lines and capture edges. `control/dodge_executor.py` holds the selected direction for a bounded duration, avoids restarting the same active dodge every frame, and suppresses repeat dodges for a handled bullet until its track disappears. `control/keyboard_events.py` releases conflicting keys before pressing a dodge direction.

The requested resting input is W+A+S+D held together. This input is preserved when there is no confirmed threat, as requested. Some games may interpret those held keys as movement rather than a neutral joystick state; in that case, a true no-movement resting state requires releasing all movement keys instead. Closing the application releases all keys held by this process.

## Threat Detection Replay (No Game Input)

Use the supplied gameplay recording in a separate replay mode to inspect Milestone 4 without running the dodge planner or keyboard executor:

```sh
.venv/bin/python main.py --threat-replay /path/to/gameplay.mov
```

The replay opens paused at frame 1. Use **Play/Pause**, **Previous**, **Next**, or the frame number control to inspect individual frames. The display shows the yellow player box, blue confirmed-bullet boxes, red predicted paths, and a per-bullet `THREAT`, `NO THREAT`, or `UNKNOWN` status. The side panel reports the path-to-box distance, the reason for the decision, and whether player tracking is direct, template-estimated, stale, or missing. A stale or missing player box is explicitly marked uncertain or unavailable.

The threat margin defaults to 10 pixels and uses the same axis-aligned expanded-box intersection as the live threat check. The replay uses the same four-times-extended red prediction as live threat detection, so the first `THREAT` frame is visible in the panel and console when the player box is available. To log the entire recording without opening a window:

```sh
.venv/bin/python main.py --threat-replay /path/to/gameplay.mov --headless
```

This replay mode does not construct or call the dodge planner, dodge executor, or keyboard controller. It logs each frame and bullet assessment to the console.

Run the synthetic regression tests with:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

## Detection and Movement Limits

This prototype uses frame differences, a saturated magenta color mask, component shape limits, and temporal motion consistency rather than a trained projectile classifier. A prediction requires at least four recent observations that pass speed, direction, size-stability, and line-fit checks. Magenta visual effects that move like projectiles can still be false positives, while projectiles with a different color or a fragmented/obscured trail can be missed. The supplied recording validates one visible projectile segment only; other game scenes and live capture still need review.

Movement-space scoring currently uses the edges of the captured image as a conservative proxy. It cannot infer actual map boundaries, walkable surfaces, walls, or obstacles from the current input. Reliable obstacle and map-boundary awareness requires a game-specific map/obstacle detector or manually calibrated playable-area input. Screen-space directions also assume that WASD movement corresponds to up/down/left/right in the captured view.

## Testing Environment

The regression tests use synthetic frames to verify yellow-box tracking, projectile color/motion filtering, multi-frame confirmation, multiple track IDs, overlay states, and prediction readiness. They also cover line intersection and safety margin behavior, direction choice around multiple prediction lines, keyboard event dispatch, and prevention of duplicate dodge starts. The supplied gameplay recording was replayed over the visible projectile segment: the magenta trail produced a confirmed track and downward prediction while the raw motion mask contained many unrelated regions. This is limited validation, not proof of reliable detection across actual gameplay; colors, effects, and capture settings may differ.

## Inspiration

This project is inspired by real-world computer vision applications, including technologies used in Tesla's driver-assistance and autonomous driving systems. Tesla vehicles use cameras, computer vision, and predictive algorithms to detect surrounding objects and estimate their future movement. Although this project operates on a much smaller scale and serves a different purpose, it applies similar foundational concepts for educational learning.

## Educational Purpose

This project was created solely for educational and research purposes. Its objective is to improve programming, computer vision, and artificial intelligence skills through experimentation and software development. It is not intended for commercial use or to promote unfair gameplay or violations of any software's Terms of Service.

---
## Testing Results


### Player Tracking Yellow Box
https://github.com/user-attachments/assets/09c242c9-3fb3-4cc5-9476-4829c8127b59





---

## Disclaimer

This project was developed solely for educational and research purposes to explore computer vision and object tracking techniques. Any use of this software that violates a game's Terms of Service or results in account restrictions, suspensions, or bans (including actions taken by Supercell) is the sole responsibility of the user. The developers assume no responsibility or liability for any consequences arising from the use or misuse of this software.

Disclaimer: This project was developed solely for educational and research purposes to explore computer vision and object tracking techniques. It is not intended to encourage or support cheating or unfair gameplay. Any use of this software that violates a game’s Terms of Service or results in account restrictions, suspensions, or bans (including actions taken by Supercell) is the sole responsibility of the user. The developers assume no responsibility or liability for any consequences arising from the use or misuse of this software.
