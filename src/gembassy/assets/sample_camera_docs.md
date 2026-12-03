# Side-Gate Outdoor Camera — Local Snapshot & Stream Specification

## Device Overview
- **Device Name**: Side-Gate Camera (`SG-CAM-01`)
- **Location**: Exterior side gate facing garden path to street
- **Connectivity**: Local LAN only (isolated VLAN, internet egress blocked at router)
- **Privacy Requirement**: Video and image frames must be analysed locally on the home computer. Never upload frames or clips to external cloud APIs.

## Frame Input Format
- **Sampling Rate**: 1 frame per second (1 fps), up to 8 frames per motion clip (up to 60 seconds supported by Gemma 4 multimodal input).
- **Resolution & Encoding**: `640x360` or `1280x720` RGB JPEG/PNG frames read from a local directory or extracted from an `.mp4` clip with `ffmpeg -vf fps=1`.

## Desired Agent Skill Behaviour
1. **Target Agent**: `Security` (role: doors, alarm, Wi-Fi, and local perimeter checks).
2. **Visual Summary**: Inspect the ordered 1 fps frames using the local Gemma 4 E4B multimodal runner and produce a concise, factual 1–2 sentence description of:
   - Whether any person, parcel, vehicle, or pet is visible at the side gate.
   - Direction of travel (entering vs. leaving through the side gate) and any notable carried item (for example, a parcel, backpack, bicycle, or exercise ball).
   - Whether the gate is left open or closed afterwards.
3. **Council Integration**: Expose the plain-English observation as `side_gate_camera` inside `Security`'s private data feed so `Security` can report it in the household group chat and `Host` can cross-reference the household calendar without exposing raw frames to other agents.
