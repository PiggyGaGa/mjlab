I am using MuJoCo Warp's native Gaussian splat renderer to generate RGB and depth observations for robot learning. The RGB output looks correct, but the depth image contains many zero-depth holes, particularly on sparse surfaces and around splat boundaries.

I traced this to the use of `_MIN_SPLAT_TRANSMITTANCE` for both RGB compositing termination and depth surface selection:

```python
_MIN_SPLAT_TRANSMITTANCE = 0.005

...

transmittance *= 1.0 - alpha
if depth < 0.0 and transmittance < wp.static(_MIN_SPLAT_TRANSMITTANCE):
  depth = hit_distances[i]
```
This records Gaussian depth only after the accumulated opacity exceeds 99.5%. A ray can therefore receive a visible Gaussian RGB contribution without receiving Gaussian depth.
When no mesh is behind the splats, the resulting depth is zero. When a mesh is behind them, the renderer falls back to the mesh depth even though the RGB pixel contains foreground Gaussian contributions. This can produce both holes and RGB/depth disagreement at occlusion boundaries.
A simple analytical example is a camera looking at a Gaussian with opacity 0.75 in front of a plane:
- The Gaussian contributes strongly to RGB.
- After the hit, the remaining transmittance is 0.25.
- Because 0.25 >= 0.005, no Gaussian depth is recorded.
- The output depth falls back to the plane behind the Gaussian.

I tested decoupling the two thresholds:
```python
# RGB compositing termination threshold.
_MIN_SPLAT_TRANSMITTANCE = 0.005

# Gaussian depth surface threshold.
_SPLAT_DEPTH_TRANSMITTANCE_THRESHOLD = 0.1
```

and changing only the depth condition:
```python
if depth < 0.0 and transmittance < wp.static(
    _SPLAT_DEPTH_TRANSMITTANCE_THRESHOLD
):
  depth = hit_distances[i]

```

This keeps RGB compositing unchanged while recording depth once accumulated opacity exceeds 90%.
I evaluated five thresholds in the same 640×480 apartment reconstruction, using the same initial camera pose, scene, and seed:

<html><head></head><body>
Depth transmittance threshold | Required accumulated opacity | Reset missing depth | Rollout mean missing depth | Rollout maximum missing depth
-- | -- | -- | -- | --
0.005 | 99.5% | 13.98% | 14.44% | 20.16%
0.05 | 95% | 7.61% | 6.48% | 13.36%
0.1 | 90% | 7.40% | 6.22% | 13.12%
0.25 | 75% | 7.20% | 6.04% | 12.85%
0.5 | 50% | 6.99% | 5.88% | 12.63%

</body></html>

The reset RGB arrays were exactly identical for every threshold, as expected.
Most of the coverage improvement occurs between 0.005 and 0.05. A threshold of 0.1 removes the remaining visible isolated holes in this scene while avoiding the stronger forward depth bias seen at higher thresholds.
For comparison, changing the threshold from 0.1 to 0.5:
- Adds valid depth to only 0.41% of reset pixels.
- Moves common valid depths toward the camera by 2.37 cm on average.
- Changes 10.94% of common valid pixels by more than 5 cm.
- Changes 2.06% by more than 10 cm.
- Produces a maximum difference of about 1.51 m.
There was no measurable memory difference and no monotonic throughput change because splat traversal and RGB compositing still terminate at the original 0.005 threshold.
Would the maintainers be open to decoupling the Gaussian RGB compositing threshold from the Gaussian depth surface threshold?
Possible API options include:
1. A separate internal depth threshold with a selected default.
2. An optional splat_depth_transmittance_threshold argument to create_render_context(), preserving 0.005 as the compatibility default.
3. A more explicit Gaussian depth mode, such as accumulated-opacity/median depth versus the current nearly opaque termination depth.
I currently have a small patch and regression test based on MuJoCo Warp 3.16.0. The test places a 0.75-opacity Gaussian at 1 m in front of a plane at 2 m and verifies that the RGB contains the Gaussian while the decoupled depth threshold records 1 m instead of falling back to the plane.
Environment:
- mujoco-warp==3.16.0
- warp-lang==1.18.0
- Python 3.13
- Linux x86_64
- NVIDIA CUDA device
I can open a PR with the threshold separation and regression test if this direction is acceptable.


bellow are the results of splat depth 
figure1 3dgs splat RGB 
figure2 depth with _SPLAT_DEPTH_TRANSMITTANCE_THRESHOLD=0.005
figure3 depth with _SPLAT_DEPTH_TRANSMITTANCE_THRESHOLD=0.05
figure4 depth with _SPLAT_DEPTH_TRANSMITTANCE_THRESHOLD=0.1
figure5 depth with _SPLAT_DEPTH_TRANSMITTANCE_THRESHOLD=0.25
figure6 depth with _SPLAT_DEPTH_TRANSMITTANCE_THRESHOLD=0.5

<img width="640" height="480" alt="figure1" src="https://github.com/user-attachments/assets/2027546b-a40f-4825-b2b0-32624d45a291" />

<img width="640" height="480" alt="figure2" src="https://github.com/user-attachments/assets/eb8b404d-528c-4112-88f9-01d007882f83" />

<img width="640" height="480" alt="figure3" src="https://github.com/user-attachments/assets/67dbc47e-98b2-4842-9e28-490d67cb49d4" />

<img width="640" height="480" alt="figure4" src="https://github.com/user-attachments/assets/4ef639d4-4f52-4f0a-9b1f-aa2b260cccee" />

<img width="640" height="480" alt="figure5" src="https://github.com/user-attachments/assets/ebc69b2c-25a6-496c-8de3-1a4294041c4d" />

<img width="640" height="480" alt="figure6" src="https://github.com/user-attachments/assets/a6f2dfb9-9f8d-44e9-91ca-91ac774e685c" />


I think _SPLAT_DEPTH_TRANSMITTANCE_THRESHOLD=0.1 is enough for depth. Alternatively, determining a more accurate threshold would require further experimental testing, as this parameter is closely related to the number of splats in the point cloud. Would it make more sense to make this parameter user-configurable?

Thanks a lot