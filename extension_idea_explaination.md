# Deep Explanation - Temporal Consistency Buffer


## The Starting Point - What LA3D Does

LA3D takes surveillance video and blurs people in it so their faces and bodies are protected, while the anomaly detection AI can still watch and detect crimes.

Every frame of the video goes through this process:

1. YOLO looks at the frame and finds every person in it
2. For each person, YOLO draws their exact body outline as a pixel map (segmentation mask)
3. Gaussian blur is applied through that pixel map - only the person's body pixels get blurred, background stays clean
4. The frame moves on to the anomaly detection AI

The system processes every frame completely independently. Frame 1 is done, forgotten, Frame 2 starts fresh, Frame 3 starts fresh. There is zero memory between frames.

---

## The Problem - Mask Flickering

YOLO is a fast lightweight model. Fast models are not perfect. On any given frame, YOLO can fail to detect a person because of:

- Motion blur - the person moved too fast between frames
- Lighting change - a shadow, flash, or glare hit the camera
- Model uncertainty - YOLO wasn't confident enough (below the 0.15 confidence threshold)
- Partial occlusion - another person briefly overlapped them

When YOLO fails to detect someone, the original LA3D code does this:

```python
if boolean_masks is not None:
    # YOLO found people → apply blur
else:
    y_anony = y  # YOLO found nobody → return RAW UNBLURRED FRAME
```

The person is completely visible in that frame. Face, clothing, body - all exposed. This is called mask flickering.

### How bad is it?

We measured it across 5 real videos totalling 8,481 frames:

| Video | Total Frames | Flicker Events | Exposed Frames | Rate |
|---|---|---|---|---|
| Burglary033 (UCF-Crime) | 1,260 | 3 | 8 | 2.16% |
| Robbery048 (UCF-Crime) | 1,411 | 5 | 14 | 1.02% |
| Shooting022 (UCF-Crime) | 4,558 | 17 | 42 | 1.01% |
| Fast.Five (XD-Violence) | 722 | 17 | 28 | 4.00% |
| Deadpool (XD-Violence) | 530 | 3 | 10 | 1.89% |
| **Total** | **8,481** | **45** | **102** | **1.43%** |

Every single video had flicker. In a 10 minute CCTV recording at 30fps, a 1.43% rate means 258 exposed frames - one every 4 seconds.

---

## The Solution - Temporal Consistency Buffer

We gave LA3D a short-term memory between frames. Instead of forgetting everything after each frame, the buffer remembers:

- Where each person was last seen (bounding box position)
- How fast and in which direction they were moving (velocity)
- What their exact body shape looked like (segmentation mask)
- How long they have been missing (frames_missing counter)

When YOLO misses someone, the buffer predicts where they should be and applies blur anyway.

The buffer has six components. Here is each one explained in full detail.

---

## Component 1 - IoU Matching (Tracking People Across Frames)

### The problem this solves

YOLO doesn't know which person in frame N+1 is the same person from frame N. It just detects boxes and gives them to you in no particular order. Every frame is a fresh set of anonymous detections.

If there are 3 people in the frame, YOLO gives you 3 boxes. Next frame, 3 boxes again. But which box from frame 2 belongs to which box from frame 1? Person 1 moved left, Person 2 moved right, Person 3 stayed still. You need to match them.

This matching is what IoU solves.

### What a bounding box is

A bounding box is just 4 numbers: `[x1, y1, x2, y2]`

```
(x1, y1) ────────────────┐
│                        │
│    person is here      │
│                        │
└──────────── (x2, y2)
```

- `x1, y1` = top left corner coordinates
- `x2, y2` = bottom right corner coordinates

That rectangle is drawn around the detected person.

### What Intersection means

Say person A is at box `[100, 50, 180, 200]` in frame N.

In frame N+1, YOLO returns a box `[105, 52, 185, 202]`. The person barely moved - 5 pixels right, 2 pixels down. The two boxes almost perfectly overlap.

Intersection = the region that is inside BOTH boxes at the same time:

```
Frame N box:      Frame N+1 box:    Intersection (▓):
┌──────────┐      ┌──────────┐        ┌────────┐
│          │    ┌─┼──────────┼─┐      │▓▓▓▓▓▓▓│
│          │    │ │          │ │      │▓▓▓▓▓▓▓│
│          │    │ │          │ │      │▓▓▓▓▓▓▓│
└──────────┘    │ └──────────┘ │      └────────┘
                └─────────────┘
```

To calculate intersection area:
```
ix1 = max(100, 105) = 105
iy1 = max(50,  52)  = 52
ix2 = min(180, 185) = 180
iy2 = min(200, 202) = 200

intersection area = (180 - 105) × (200 - 52) = 75 × 148 = 11,100 pixels
```

### What Union means

Union = total area covered by EITHER box - everything inside box 1 OR box 2 OR both:

```
area of box 1 = (180-100) × (200-50)  = 80 × 150 = 12,000
area of box 2 = (185-105) × (202-52)  = 80 × 150 = 12,000
intersection  = 11,100

union = 12,000 + 12,000 - 11,100 = 12,900
```

You subtract intersection because both boxes include it - without subtracting you'd count it twice.

### What IoU is

IoU = Intersection divided by Union:

```
IoU = 11,100 / 12,900 = 0.86
```

IoU is always between 0 and 1:
- IoU = 1.0 → boxes are perfectly identical
- IoU = 0.0 → boxes don't overlap at all
- IoU = 0.86 → 86% overlap → almost certainly same person

### The threshold

We use a threshold of 0.40. If IoU > 0.40 → same person, update their record. If IoU < 0.40 → different person or new person.

Why 0.40? It's a standard threshold in computer vision tracking. Low enough to handle fast movement, high enough to not accidentally match people far apart.

### The full matching process each frame

Say the buffer has Person A and Person B tracked. YOLO returns two new boxes.

```
Compare every tracked person vs every new detection:

Person A vs new Box 1: IoU = 0.86  ← high overlap → same person
Person A vs new Box 2: IoU = 0.00  ← no overlap
Person B vs new Box 1: IoU = 0.00  ← no overlap
Person B vs new Box 2: IoU = 0.79  ← high overlap → same person

Result:
Person A → matched to Box 1 → update their entry ✓
Person B → matched to Box 2 → update their entry ✓
```

If a tracked person has no match above 0.40 → YOLO missed them → buffer kicks in.

### What the buffer stores for each person

```
Person ID 3:
  bbox:           [105, 52, 185, 202]   ← last known bounding box
  velocity:       [5.0, 2.0]            ← pixels/frame (vx, vy)
  mask:           [boolean array]       ← exact pixel silhouette
  frames_missing: 0                     ← currently detected
  confidence:     1.0                   ← full confidence
  prev_gray:      [grayscale crop]      ← for optical flow
```

---

## Component 2 - Velocity Vectors

### What velocity means here

Velocity is how fast something is moving and in which direction. In video frames we don't care about km/h - we care about pixels per frame.

In a video frame, coordinates work like this:

```
(0,0) ──────────────────────→ x increases going RIGHT
  │
  │
  ↓
y increases going DOWN
```

Important: y increases downward. Moving down means y gets bigger. Moving up means y gets smaller.

### What a bounding box center is

The center of a bounding box `[x1, y1, x2, y2]` is:

```
center_x = (x1 + x2) / 2
center_y = (y1 + y2) / 2
```

Example: box `[100, 50, 180, 200]`
```
center_x = (100 + 180) / 2 = 140
center_y = (50 + 200) / 2  = 125
```

### Computing velocity

We compute velocity from the displacement of the bounding box center between the last two detected frames:

```
Frame N:    bounding box center = (140, 125)
Frame N+1:  bounding box center = (145, 127)

vx = 145 - 140 = +5   → moving 5 pixels per frame to the RIGHT
vy = 127 - 125 = +2   → moving 2 pixels per frame DOWNWARD
```

Sign convention:
- Positive vx → moving right
- Negative vx → moving left
- Positive vy → moving down
- Negative vy → moving up

### Why center and not corner?

YOLO's bounding box size fluctuates slightly between frames even for the same person - an arm moves and the box gets 2 pixels wider. Corners shift around because of this. The center stays roughly stable regardless of small box size changes. So center displacement gives a cleaner velocity measurement.

### Using velocity to predict position

When YOLO misses someone:

```
predicted position = last known position + velocity × frames_missing

shift_x = vx × frames_missing = 5 × 1 = 5 pixels (after 1 missed frame)
shift_y = vy × frames_missing = 2 × 1 = 2 pixels

After 2 missed frames:
shift_x = 5 × 2 = 10 pixels
shift_y = 2 × 2 = 4 pixels
```

This assumes they kept moving at the same speed and direction. Reasonable for 1-3 frames (33-100ms). People don't randomly teleport in 100ms.

---

## Component 3 - Mask Propagation

### What a segmentation mask is

When YOLO detects a person, it doesn't just give a rectangle. It gives a segmentation mask - a grid of True/False values the same size as the video frame.

```
Frame is 320 × 240 pixels
Mask is also 320 × 240

Each value:
  True  = this pixel belongs to the person's body
  False = this pixel is background
```

Visualised:

```
. . . . . . . . . . .     (. = False = background)
. . . X X X X . . . .     (X = True  = person body)
. . X X X X X X . . .
. . X X X X X X X . .
. . . X X X X X . . .
. . . . X X X . . . .
. . . . . . . . . . .
```

The X pixels form the exact silhouette of the person - head, shoulders, arms, torso, legs. Not a rectangle. The actual body shape.

### Why mask is better than bounding box

A bounding box is a rectangle that contains the person but also everything around them - wall behind them, floor beneath them.

```
Bounding box:              Segmentation mask:
┌──────────────┐           . . . . . . . .
│  . . . . . . │           . . X X X . . .
│  . X X X . . │    vs     . X X X X X . .
│  X X X X X . │           . X X X X X X .
│  X X X X X . │           . . X X X X . .
│  . X X X . . │           . . . X X . . .
└──────────────┘           . . . . . . . .
```

If we blur the bounding box, background inside the rectangle gets blurred too. If we blur through the mask, only the exact person pixels get blurred. Background is untouched.

### How mask shifting works

When YOLO misses someone and we have their velocity (vx=5, vy=2, frames_missing=1):

```
shift_x = 5 × 1 = 5 pixels right
shift_y = 2 × 1 = 2 pixels down
```

We translate every True pixel in the stored mask by (+5, +2):

```
Stored mask (frame N+1):     Shifted mask (frame N+2 prediction):
. . . . . . . . .             . . . . . . . . .
. . X X X . . . .    →        . . . . X X X . .   moved right 5, down 2
. X X X X X . . .             . . . . . X X X X
. X X X X X X . .             . . . . . X X X X X
. . X X X X . . .             . . . . . . X X X .
. . . X X . . . .             . . . . . . . X X .
. . . . . . . . .             . . . . . . . . . .

X = person pixels  →  BLURRED
. = background     →  UNTOUCHED
```

Every X pixel moved 5 right and 2 down. The person's body shape is preserved. The background around them is untouched.

### Applying blur through the shifted mask

1. Apply Gaussian blur to the entire frame → fully blurred version
2. For every pixel where shifted mask = True → copy blurred pixel to output
3. For every pixel where shifted mask = False → keep original unblurred pixel

Result: person blurred through their predicted position. Background clean.

### What if prediction is slightly off?

Say person moved 7 pixels right but we predicted 5. The mask is 2 pixels off. It covers ~85-90% of the person's actual pixels. The edge gets slightly wrong but the core of the person is still blurred. For 1-2 frame gaps at normal walking speed, this error is tiny and acceptable.

---

## Component 4 - Confidence Decay

### Why prediction reliability decreases over time

The longer someone has been missing, the less reliable our velocity prediction becomes:

- 1 frame missing (33ms): person probably moved about 5 pixels. Prediction very reliable.
- 2 frames missing (67ms): person might have slowed or started turning. Getting shakier.
- 3 frames missing (100ms): person could have stopped, turned around, or accelerated. Quite uncertain.

If we always blur at full strength, a slightly-off prediction might blur background pixels near the person at full intensity. That causes visible background spill.

### The formula

```
confidence = 1.0 - (0.15 × frames_missing)
```

Breaking it down:
- `frames_missing = 0` → YOLO detected → `confidence = 1.00` → 100% strength
- `frames_missing = 1` → `confidence = 1.0 - 0.15 = 0.85` → 85% strength
- `frames_missing = 2` → `confidence = 1.0 - 0.30 = 0.70` → 70% strength
- `frames_missing = 3` → `confidence = 1.0 - 0.45 = 0.55` → 55% strength

The 0.15 is the decay rate - each missing frame reduces confidence by 15 percentage points.

### What blur strength means - kernel size

Gaussian blur works by replacing each pixel with a weighted average of its neighbors. The kernel size determines how many neighbors:

```
3×3 kernel  → 9 neighbors  → very light blur
7×7 kernel  → 49 neighbors → moderate blur
11×11 kernel → 121 neighbors → strong blur
13×13 kernel → 169 neighbors → full blur (our default)
```

Bigger kernel = more neighbors = stronger blur = face more hidden.

Scaling by confidence:
```
base_kernel = 13

frames_missing = 0 → confidence = 1.00 → kernel = 13 × 1.00 = 13 → 13×13
frames_missing = 1 → confidence = 0.85 → kernel = 13 × 0.85 = 11 → 11×11
frames_missing = 2 → confidence = 0.70 → kernel = 13 × 0.70 = 9  →  9×9
frames_missing = 3 → confidence = 0.55 → kernel = 13 × 0.55 = 7  →  7×7
```

One rule: kernel must always be odd (3, 5, 7, 9, 11, 13). Gaussian blur math requires a center pixel. If calculation gives even number, add 1.

### Visual effect across frames

```
Frame N:    YOLO detected → 13×13 → strong blur, face fully hidden ████
Frame N+1:  YOLO missed   → 11×11 → slightly lighter             ███
Frame N+2:  YOLO missed   →  9×9  → lighter blur                 ██
Frame N+3:  YOLO missed   →  7×7  → lightest blur                █
Frame N+4:  YOLO detected → 13×13 → snaps back to full           ████
```

Gradual fade rather than hard cut. Even at 55% confidence the person is meaningfully blurred - not perfect but far better than a raw frame.

### When confidence snaps back

The moment YOLO redetects the person - IoU match found, `frames_missing` resets to 0 - confidence immediately jumps back to 1.0. Full 13×13 blur resumes. No gradual recovery. Instant snap because we now have a fresh real mask.

---

## Component 5 - Max Shift Cap

### The fast motion problem

Everything above works well for a person walking normally. Their velocity is steady - 5 pixels/frame. After 1 missed frame we predict 5 pixels away. The mask lands roughly where they are.

But what if someone suddenly sprints, jumps, or makes a sudden action - like in an action movie clip?

Say a person was walking at 5 pixels/frame. Then they sprint. In one frame they jump 40 pixels right. YOLO misses that frame because of motion blur.

Our buffer doesn't know they accelerated. It only knows the last measured velocity: 5 pixels/frame.

Prediction: shift = 5 × 1 = 5 pixels.
Reality: person moved 40 pixels.
Error: 35 pixels off.

The shifted mask lands on empty background - a wall, the floor, empty air - not on the person at all. We blur the wrong place and the person's face is still visible.

### Computing the actual shift distance

```
shift_x = vx × frames_missing
shift_y = vy × frames_missing

actual_shift = √(shift_x² + shift_y²)
```

This is the straight-line distance the mask would travel. Basic Pythagoras.

Example:
```
vx = 5, vy = 2, frames_missing = 1
shift_x = 5, shift_y = 2
actual_shift = √(5² + 2²) = √(25 + 4) = √29 = 5.4 pixels
```

### The threshold

```
frame_width = 320 pixels
max_shift   = 0.20 × 320 = 64 pixels
```

Why 64 pixels? Why 20%?

- Person walking normally: 3-8 pixels/frame × 3 frames = 9-24 pixels. Well within 64. Prediction reliable. ✓
- Person jogging: 10-15 pixels/frame × 3 frames = 30-45 pixels. Still within 64. Prediction usable. ✓
- Person making sudden action: 30-50 pixels/frame × 2 frames = 60-100 pixels. Exceeds 64. Prediction unreliable. ✗

20% of frame width is the threshold that allows normal movement through while rejecting sudden fast movements.

### What happens when cap triggers

```
if actual_shift > 64 pixels:
    skip this fallback entirely
    do not blur anything for this person this frame
```

We do nothing. That sounds bad - we're exposing the face for that frame. But the alternative is worse: blurring a patch of background that has nothing to do with the person. That's both visually wrong and provides zero privacy protection.

Better to have one honest exposed frame than to blur the wrong wall.

### Why Fast.Five had more remaining frames

Fast.Five is action movie footage - car chases, explosions, people running. Many flicker events happen exactly during sudden fast movements. The velocity from the walking frames before the action doesn't predict the sprint frame correctly. Max shift cap fires. Those frames get skipped.

That's why Fast.Five's reduction is 82.1% rather than 100%. Those remaining frames are not buffer failures - they are frames where the cap made the right decision: skip rather than blur the wrong thing.

---

## Component 6 - Track Expiry

### The problem of lingering tracks

Imagine YOLO detects a person in frame 50. They're tracked in the buffer. They walk across the frame normally.

At frame 200 they walk off the edge of the camera view. They're gone. They left the scene.

But the buffer doesn't know that. It still has their entry. Every frame after that, it keeps incrementing `frames_missing`, keeps predicting position - shifting the mask further and further, potentially applying blur to completely wrong regions for hundreds of frames.

We're blurring a person who isn't even in the video anymore.

### The solution - simple counter limit

Every frame YOLO doesn't detect someone, `frames_missing` goes up by 1:

```
Frame 200: YOLO detects person   → frames_missing = 0
Frame 201: YOLO detects person   → frames_missing = 0
Frame 202: YOLO misses person    → frames_missing = 1  → predict, apply blur
Frame 203: YOLO misses person    → frames_missing = 2  → predict, apply blur
Frame 204: YOLO misses person    → frames_missing = 3  → predict, apply blur
Frame 205: YOLO misses person    → frames_missing = 4  → DELETE from buffer
```

When `frames_missing` exceeds 3, we delete that person's entry from the buffer entirely.

### Why 3 frames?

3 frames at 30fps = 100 milliseconds.

Genuine YOLO flicker - the kind we're fixing - lasts 1-2 frames maximum. It's a momentary glitch. YOLO misses for a blink and immediately finds the person again.

If someone has been missing for more than 100ms:
- They genuinely walked off camera
- They went behind a wall or large object
- The prediction has drifted too far to be useful anyway

Keeping them in the buffer past 3 frames means making increasingly unreliable predictions. Better to delete and start fresh if they reappear.

### What happens when they come back

If the person walks back on screen after being deleted, YOLO detects them again. The buffer treats them as a brand new person - creates a fresh entry, velocity starts at zero, confidence at 1.0. Correct behavior.

### The remaining 9 exposed frames

Every single one of the 9 remaining exposed frames in our results is a case where `frames_missing` exceeded 3. The person was genuinely absent for more than 100ms. The buffer correctly identified "this has gone on too long, I shouldn't keep predicting" and stopped.

These are not failures. They are the system working as designed.

---

## The Optical Flow Addition

After implementing the six components above (giving 89.2% reduction), we added one more improvement specifically for fast motion cases - the frames where the max shift cap was correctly skipping predictions but leaving faces exposed.

---

### Start with a real life example

You're watching a video of a football rolling across grass. You pause it on frame 1, then frame 2.

In frame 1 the ball is at position (100, 150).
In frame 2 the ball is at position (115, 152).

You can see it moved - 15 pixels right, 2 pixels down. That movement you just observed by looking at the image pixels is exactly what optical flow computes. Automatically. For every point you care about.

---

### Why we needed it

Remember the max shift cap. When someone moves too fast, linear velocity prediction overshoots 64 pixels and we skip the blur entirely.

The problem with linear velocity is it's based on bounding box center displacement - one number from one measurement taken at the last detected frame. If someone was walking at 5 pixels/frame and then suddenly sprints, the last recorded velocity is still 5 pixels/frame. Completely wrong for the sprint frame.

Optical flow doesn't use the stored velocity number at all. It looks directly at the actual image pixels between the previous frame and the current frame and asks - "where did these specific points actually move?" It measures the real movement happening right now, not an estimate from a previous moment.

---

### What "sparse" means

There are two kinds of optical flow:

**Dense optical flow** - computes motion for every single pixel in the entire frame. Very accurate. Very slow. Hundreds of milliseconds per frame. Would destroy LA3D's real-time performance.

**Sparse optical flow** - picks a small number of specific interesting points and tracks only those. Much faster - a few milliseconds. This is what we use.

Sparse just means we track a handful of carefully chosen points rather than every pixel in the image.

---

### Step 1 - Finding good points to track

We don't pick random pixels to track. We specifically look for pixels that have strong distinctive texture around them - corners, edges, distinctive patterns.

Why texture matters: imagine a pixel on a plain white wall. It looks identical to every pixel around it. If you try to find where it went in the next frame, you can't - every spot on the wall looks the same. You have no way to match it.

But a pixel at the corner of a person's shoulder - where the arm meets the body - has a distinctive pattern. No other pixel in the image looks quite like that specific corner shape. You can find it reliably in the next frame because it's unique.

We use OpenCV's `goodFeaturesToTrack` function to automatically find these distinctive points in the person's bounding box region from the previous frame:

```python
pts = cv2.goodFeaturesToTrack(
    prev_gray_crop,    ← grayscale crop of person's bbox
    maxCorners=20,     ← find up to 20 good points
    qualityLevel=0.2,  ← minimum quality threshold
    minDistance=3,     ← points must be at least 3px apart
    blockSize=5        ← neighborhood size for corner detection
)
```

Example: on a person's bounding box crop, it might find points at:
- Corner of their shoulder
- Edge of their elbow
- Corner of their jacket collar
- Edge of their head silhouette

If fewer than 3 good points are found - the region has no trackable texture (maybe just a blurry blob) - optical flow fails gracefully and we skip. Better to skip than to track nothing meaningful.

---

### Step 2 - Tracking those points to the next frame

We have the corner points from the previous frame. We have the current frame. Lucas-Kanade finds where each point moved.

How it works conceptually: for each tracked point, take a small window around it (15×15 pixels). Search the current frame for the region that best matches that window pattern. The displacement between old position and new position is the motion vector.

```
Previous frame:              Current frame:
Point at (140, 125)          Searching for same pattern...
Small 15×15 window:          
  ┌─────────────┐            Found at (148, 127)
  │  ░░░███░░░  │            
  │  ░███████░  │            Motion vector: (+8, +2)
  │  ░░░███░░░  │            8 pixels right, 2 pixels down
  └─────────────┘            
```

We do this for all 20 tracked points simultaneously. Each point gets its own motion vector (vx, vy).

Lucas-Kanade also returns a `status` array for each point:
- status = 1 → point was successfully tracked
- status = 0 → tracking failed (point disappeared, went out of frame, or pattern changed too much)

We keep only the successfully tracked points.

---

### Step 3 - Getting a reliable velocity from multiple points

After tracking we have up to 20 motion vectors - one per successfully tracked point. Some of them might be wrong - a point on the background behind the person (if the bounding box extends slightly beyond the body), or a point that coincidentally matched a wrong location.

Instead of averaging (mean), we take the **median**:

```
15 successfully tracked points
X displacements: [7, 8, 8, 9, 7, 6, 8, 50, 7, 8, 9, 8, 7, 8, 8]
                                              ↑
                                         outlier - tracked a background point

Mean   = (sum of all) / 15 = 10.5  ← pulled upward by the outlier 50
Median = sort them, take middle value = 8  ← not affected by outlier at all
```

The median is the middle value when all values are sorted. One bad outlier doesn't change it. This makes our velocity estimate robust - even if 3-4 points track incorrectly, the median of 15 points is still reliable.

```
Final optical flow velocity: vx = 8.0, vy = 2.0
```

---

### Step 4 - Checking if optical flow is trustworthy enough

We compute the predicted shift with the optical flow velocity:

```
of_shift_x = of_vx × frames_missing = 8 × 1 = 8 pixels
of_shift_y = of_vy × frames_missing = 2 × 1 = 2 pixels
of_shift   = √(8² + 2²) = 8.2 pixels
```

We allow optical flow to have a slightly larger cap than linear velocity - 96 pixels (1.5× the 64px linear cap) - because optical flow is a more direct measurement. It measured the real motion from the image, not an estimate from a previous frame.

```
if of_shift ≤ 96px → use optical flow velocity → shift mask → apply blur ✓
if of_shift > 96px → person is moving too fast even for optical flow → skip ✗
```

---

### Step 5 - Applying blur with the optical flow velocity

Once we have a reliable velocity from optical flow, everything else is exactly the same as the linear velocity path:

1. Shift the stored segmentation mask by `(of_vx × frames_missing, of_vy × frames_missing)`
2. Update the stored velocity with the optical flow estimate (so next frame has a better velocity)
3. Apply confidence-weighted blur through the shifted mask
4. Paste only through the person-shaped pixels, background untouched

The key extra benefit: we update the stored velocity in the buffer with the optical flow measurement. So if the person keeps moving at this new speed, the next frame's linear velocity prediction will already be accurate. Optical flow corrects the velocity estimate for future frames too.

---

### The key difference from linear velocity - visual summary

```
Linear velocity approach:
  "They were moving at 5px/frame when I last saw them (3 frames ago).
   I'll assume they're still at 5px/frame."
   → Prediction: 15 pixels away
   → Reality: person sprinted, actually 45 pixels away
   → Error: 30 pixels → max shift cap fires → no blur ✗

Optical flow approach:
  "Let me look at the actual image pixels right now.
   The corner of their shoulder moved from (140,125) to (155,128).
   That's 15 pixels right, 3 pixels down. That's the real motion."
   → Prediction: 15 pixels away (matches reality)
   → Blur applied at correct location ✓
```

Linear velocity uses past information to guess the present.
Optical flow uses present information to measure the present directly.

---

### Why it's only a fallback - not always used

Optical flow adds ~2-3ms per frame when it runs. It also requires storing the previous frame's grayscale crop per tracked person in memory.

If linear velocity already works (shift < 64px), optical flow would give nearly the same result at extra cost. No point running it when we don't need it.

So the order is:
1. Try linear velocity first (essentially free)
2. If linear fails (shift > 64px) → try optical flow (~2-3ms)
3. If optical flow also fails → skip entirely

We only pay the optical flow cost on the small fraction of frames where linear velocity failed.

---

### What optical flow achieved in numbers

| | Exposed frames | Reduction |
|---|---|---|
| Original LA3D | 102 | baseline |
| With buffer (no optical flow) | 11 | 89.2% |
| With buffer + optical flow | 9 | **91.2%** |

2 frames recovered on Fast.Five - exactly the fast-motion frames where linear velocity was overshooting but optical flow could still get a reliable measurement directly from the pixels.

Small improvement in absolute numbers but meaningful - those 2 frames were the hardest cases, genuine fast motion, and optical flow handled them correctly.

---

### One sentence summary

Optical flow looks at the actual image pixels to measure where a person moved between frames, rather than guessing based on their last known speed - making it more accurate for fast motion scenes where linear velocity prediction breaks down.

---

## Complete System - Everything Together

Every frame of video goes through this:

```
┌─────────────────────────────────────────────────────┐
│  YOLO runs → detects N people                       │
└──────────────────┬──────────────────────────────────┘
                   │
       ┌───────────┴───────────┐
       │                       │
  Person matched          New person
  to existing track        entering scene
  (IoU > 0.40)            (no match found)
       │                       │
  Update buffer:          Create new entry:
  - new bbox              - bbox
  - compute velocity      - velocity = (0,0)
    (center displacement) - mask from YOLO
  - store new mask        - frames_missing = 0
  - frames_missing = 0    - confidence = 1.0
  - confidence = 1.0
       │                       │
       └───────────┬───────────┘
                   │
            Apply normal blur
            through YOLO mask ✓
                   │
┌──────────────────▼──────────────────────────────────┐
│  For each tracked person YOLO MISSED this frame:    │
│                                                     │
│  frames_missing += 1                                │
│                                                     │
│  if frames_missing > 3:                             │
│      delete from buffer (person left scene)         │
│      skip                                           │
│  else:                                              │
│      confidence = 1.0 - 0.15 × frames_missing      │
│      shift_x = vx × frames_missing                 │
│      shift_y = vy × frames_missing                 │
│      actual_shift = √(shift_x² + shift_y²)         │
│                                                     │
│      if actual_shift ≤ 64px:                        │
│          use linear velocity → go to BLUR           │
│      else:                                          │
│          try optical flow                           │
│          if optical flow gives shift ≤ 96px:        │
│              use optical flow → go to BLUR          │
│          else:                                      │
│              skip (fast motion, unreliable)         │
│                                                     │
│  BLUR:                                              │
│      shifted_mask = translate(mask, shift_x, shift_y)
│      kernel = round(13 × confidence), make odd     │
│      crop = frame[bbox]                             │
│      blurred_crop = gaussian_blur(crop, kernel)    │
│      paste blurred_crop through mask onto frame    │
└─────────────────────────────────────────────────────┘
```

---

## Results

### Privacy improvement

| Video | Before | After | Reduction |
|---|---|---|---|
| Burglary033 | 8 frames | 0 frames | **100%** |
| Robbery048 | 14 frames | 1 frame | **92.9%** |
| Shooting022 | 42 frames | 3 frames | **92.9%** |
| Fast.Five | 28 frames | 5 frames | **82.1%** |
| Deadpool | 10 frames | 0 frames | **100%** |
| **Total** | **102 frames** | **9 frames** | **91.2%** |

### VAD scores preserved

| Video | Original | With Buffer | Change |
|---|---|---|---|
| Burglary033 | 0.1548 | 0.1548 | +0.00003 |
| Robbery048 | 0.2105 | 0.2138 | +0.00330 |
| Shooting022 | 0.3953 | 0.3935 | -0.00179 |
| Fast.Five | 0.6089 | 0.5969 | -0.01205 |
| Deadpool | 0.5486 | 0.5446 | -0.00399 |

Maximum change: -0.012 (1.2% on 0-1 scale). Negligible.

### Processing overhead

| | Time |
|---|---|
| Original | 307.5 ms/frame |
| With buffer | 321.9 ms/frame |
| Overhead | +14.45 ms (+5%) |