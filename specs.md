# Shape Detector — Technical Specification

## 1. Overview

Implement `detectShapes()` in `src/main.ts` to detect and classify 5 geometric shapes (circle, triangle, rectangle, pentagon, star) from canvas `ImageData`. No external CV libraries allowed — browser-native APIs and math only.

### Input/Output Contract

```
Input:  ImageData (RGBA pixel buffer from canvas)
Output: DetectionResult { shapes: DetectedShape[], processingTime, imageWidth, imageHeight }
```

Each `DetectedShape` contains: `type`, `confidence`, `boundingBox`, `center`, `area`.

### Image Characteristics (from test data analysis)

- SVGs rendered to canvas → clean anti-aliased edges
- **Black filled shapes** on **white backgrounds**
- Some images have gray noise tiles (opacity 0.1–0.3) and gray distractor lines
- Shapes are non-overlapping but may be near noise elements
- Image sizes: 200x200 to 350x220

---

## 2. Algorithm Pipeline

```
ImageData → Grayscale → Threshold → Contour Trace → Simplify → Classify → Output
```

### Stage 1: Grayscale Conversion

Convert RGBA to single-channel grayscale using luminance formula:

```
gray = 0.299 * R + 0.587 * G + 0.114 * B
```

Output: `Uint8Array` of width × height grayscale values (0–255).

### Stage 2: Binary Thresholding

Convert grayscale to binary (0 or 1) to separate shapes from background.

- **Threshold value**: ~128 (shapes are black ≈0, background is white ≈255)
- Pixels with `gray < threshold` → foreground (1)
- Pixels with `gray >= threshold` → background (0)
- **Noise filtering**: Gray noise tiles have opacity 0.1–0.3, producing pixel values ~180–230 on white. These stay above threshold and are correctly excluded.

Output: `Uint8Array` binary mask.

### Stage 3: Connected Component Labeling

Use **flood-fill** (BFS) to find connected regions of foreground pixels.

Algorithm:
1. Scan pixels left-to-right, top-to-bottom
2. When an unlabeled foreground pixel is found, BFS flood-fill to find all connected foreground pixels (8-connectivity)
3. Record each component as a list of pixel coordinates
4. **Filter small components**: Discard components with area < `MIN_AREA` (e.g., 50 pixels) — these are noise or anti-aliasing artifacts

Output: Array of connected components, each with pixel coordinates.

### Stage 4: Contour Extraction

For each connected component, extract its **outer boundary** using a **Moore neighborhood tracing** algorithm.

Algorithm:
1. Find the topmost-leftmost pixel of the component
2. Walk the boundary by following the contour clockwise using 8-neighbor directions
3. Record boundary pixel coordinates in order
4. Stop when returning to the starting pixel

Output: Ordered array of boundary `Point[]` for each component.

### Stage 5: Contour Simplification (Douglas-Peucker)

Reduce boundary points to a simplified polygon that preserves the shape.

Algorithm: **Ramer-Douglas-Peucker**
1. Draw a line from the first to last point of the contour
2. Find the point with the maximum perpendicular distance to the line
3. If distance > `epsilon`, recursively simplify both halves
4. Otherwise, discard intermediate points

**Epsilon tuning**:
- Use `epsilon = perimeter * 0.015` (1.5% of perimeter) as starting point
- This balances keeping enough vertices for pentagons/stars while merging noise on circles

Output: Simplified polygon vertices for each contour.

### Stage 6: Shape Classification

Classify each simplified contour based on **vertex count** and **geometric properties**.

#### Classification Decision Tree

```
vertex_count = len(simplified_polygon)

if vertex_count <= 2:
    → discard (line or noise)

if vertex_count == 3:
    → TRIANGLE

if vertex_count == 4:
    → RECTANGLE (validate with angle checks)

if vertex_count == 5:
    → PENTAGON (validate with regularity check)

if vertex_count == 10:
    → STAR (validate with alternating radius pattern)

if vertex_count > 8 and is_circular(contour):
    → CIRCLE

else:
    → attempt fuzzy matching (see below)
```

#### Circle Detection

Circles will simplify to many-vertex polygons (>8 vertices). Detect by:

1. Compute centroid of the contour
2. Compute distance from centroid to each contour point
3. Calculate **coefficient of variation** (stddev / mean) of distances
4. If CV < 0.1 → circle (all points roughly equidistant from center)

#### Triangle Validation

- Simplified polygon has exactly 3 vertices
- Validate: all 3 interior angles are between 10° and 170° (reject degenerate triangles)

#### Rectangle Validation

- Simplified polygon has exactly 4 vertices
- Validate: all 4 interior angles are approximately 90° (within ±15°)
- If angles don't match but the shape has 4 sides, still classify as rectangle (handles rotated rectangles where DP may produce slight angle variation)

#### Pentagon Validation

- Simplified polygon has exactly 5 vertices
- Validate regularity: compute distances between consecutive vertices — standard deviation of edge lengths should be low relative to mean
- Interior angles should each be approximately 108° (within ±20°)

#### Star Detection

Stars have a distinctive **concave-convex alternating** pattern:

1. Compute centroid
2. Compute distance from centroid to each vertex
3. Check for alternating long-short-long-short pattern in radii
4. A 5-pointed star should have 10 vertices (5 outer tips + 5 inner valleys)
5. Ratio of inner to outer radius should be roughly 0.38–0.50

#### Fuzzy Matching (fallback)

If vertex count doesn't match expected values exactly (due to DP epsilon sensitivity):

- **3–4 vertices**: Try adjusting epsilon slightly and re-simplify
- **6–8 vertices**: Could be a pentagon with extra vertices or a rough circle → check circularity metric
- **9–12 vertices**: Could be a star or circle → check alternating radius pattern first, then circularity

---

## 3. Metric Computation

For each detected shape, compute:

### Bounding Box
```
x = min(contour_points.x)
y = min(contour_points.y)
width = max(contour_points.x) - x
height = max(contour_points.y) - y
```

### Center Point
- For circles: centroid of contour (mean of all boundary points)
- For polygons: centroid using the shoelace-derived formula:
  ```
  Cx = (1/6A) * Σ (xi + xi+1)(xi*yi+1 - xi+1*yi)
  Cy = (1/6A) * Σ (yi + yi+1)(xi*yi+1 - xi+1*yi)
  ```

### Area
- For circles: `π * r²` where `r` = mean distance from centroid to boundary
- For polygons: Shoelace formula:
  ```
  A = 0.5 * |Σ (xi*yi+1 - xi+1*yi)|
  ```
- Alternative: count foreground pixels in the connected component (most accurate)

### Confidence Score
Base confidence on how well the shape matches its classification criteria:

| Shape     | High confidence (≥0.9)              | Medium (0.7–0.9)                  |
|-----------|--------------------------------------|-----------------------------------|
| Circle    | CV < 0.05                            | CV 0.05–0.10                      |
| Triangle  | 3 vertices, valid angles             | 3 vertices, one angle near limit  |
| Rectangle | 4 vertices, angles ~90°              | 4 vertices, angles ±10–15°        |
| Pentagon  | 5 vertices, regular edges            | 5 vertices, irregular edges       |
| Star      | 10 vertices, clear alternating radii | 8–12 vertices, some pattern match |

Apply confidence penalties:
- Small shapes (area < 200px): -0.10
- Noisy background detected: -0.05
- Vertex count required re-simplification: -0.10

---

## 4. Edge Cases & Special Handling

### No Shapes (no_shapes.png)
- After connected component labeling, if no component exceeds `MIN_AREA`, return empty `shapes[]`
- Lines and text produce thin components that fall below area threshold

### Very Small Shapes (edge_cases.png — tiny triangle)
- Lower `MIN_AREA` threshold to ~30px for components
- Small shapes get lower confidence scores

### Rotated Shapes (edge_cases.png — rotated rectangle)
- DP simplification naturally handles rotation — it finds the actual corners regardless of orientation
- Rectangle angle validation should use ±15° tolerance to account for aliasing on rotated shapes

### Noisy Backgrounds (noisy_background.png)
- Gray noise tiles (opacity 0.1–0.3) produce pixel values well above threshold → filtered at binarization
- Gray distractor lines are thin → filtered at connected component stage by area

### Multiple Shapes (mixed_shapes_simple.png, complex_scene.png)
- Connected component labeling naturally separates non-overlapping shapes
- Each component is classified independently

---

## 5. Constants & Tuning Parameters

```typescript
const GRAYSCALE_THRESHOLD = 128;      // Binary threshold
const MIN_COMPONENT_AREA = 50;         // Minimum pixels for a valid shape
const DP_EPSILON_RATIO = 0.015;        // Douglas-Peucker epsilon as ratio of perimeter
const CIRCLE_CV_THRESHOLD = 0.10;      // Max coefficient of variation for circle
const RECT_ANGLE_TOLERANCE = 15;       // Degrees tolerance for 90° check
const PENTAGON_ANGLE_TOLERANCE = 20;   // Degrees tolerance for 108° check
const STAR_RADIUS_RATIO_MIN = 0.30;    // Min inner/outer radius ratio for star
const STAR_RADIUS_RATIO_MAX = 0.55;    // Max inner/outer radius ratio for star
```

---

## 6. Performance Budget

Target: **< 500ms per image** (well under the 2000ms limit).

| Stage                    | Expected Time |
|--------------------------|---------------|
| Grayscale conversion     | ~5ms          |
| Binary thresholding      | ~2ms          |
| Connected components     | ~20ms         |
| Contour extraction       | ~10ms         |
| Contour simplification   | ~5ms          |
| Classification           | ~5ms          |
| **Total**                | **~50ms**     |

Largest images are 350×220 = 77,000 pixels — all operations are O(n) or O(n log n) on pixel count.

---

## 7. File Structure

All implementation goes in **`src/main.ts`** within and around the `ShapeDetector` class. Helper functions are private methods or module-level functions in the same file.

### Code Organization within main.ts

```
// --- Types (existing) ---
// Point, DetectedShape, DetectionResult interfaces

// --- Helper functions ---
// toGrayscale(imageData) → Uint8Array
// toBinary(grayscale, threshold) → Uint8Array
// findConnectedComponents(binary, width, height) → Component[]
// traceContour(component, binary, width, height) → Point[]
// douglasPeucker(points, epsilon) → Point[]
// classifyShape(simplified, contour, componentArea) → { type, confidence }
// computeMetrics(contour, component, type) → { boundingBox, center, area }

// --- ShapeDetector class ---
// detectShapes(imageData) → orchestrates the pipeline
```

---

## 8. Acceptance Criteria

Based on the evaluation rubric:

| Metric                  | Target                                    |
|-------------------------|-------------------------------------------|
| Shape detection         | Detect all shapes in all 10 test images   |
| False positives         | 0 shapes detected in no_shapes.png        |
| Classification accuracy | ≥90% correct type assignment              |
| Bounding box IoU        | ≥0.7 with ground truth                    |
| Center point accuracy   | < 10px distance from ground truth         |
| Area accuracy           | < 15% error from ground truth             |
| Processing time         | < 500ms per image                         |

---

## 9. Test Images Summary

| Image                    | Shapes Expected         | Difficulty |
|--------------------------|-------------------------|------------|
| circle_simple.png        | 1 circle                | Easy       |
| triangle_basic.png       | 1 triangle              | Easy       |
| rectangle_square.png     | 1 rectangle (square)    | Easy       |
| pentagon_regular.png     | 1 pentagon              | Easy       |
| star_five_point.png      | 1 star                  | Easy       |
| mixed_shapes_simple.png  | circle + triangle + rect| Medium     |
| complex_scene.png        | circle + rect + star    | Medium     |
| edge_cases.png           | tiny triangle + rotated rect | Hard  |
| noisy_background.png     | circle + pentagon       | Hard       |
| no_shapes.png            | none (false positive test) | Easy    |
