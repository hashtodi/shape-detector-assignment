import "./style.css";
import { SelectionManager } from "./ui-utils.js";
import { EvaluationManager } from "./evaluation-manager.js";

export interface Point {
  x: number;
  y: number;
}

export interface DetectedShape {
  type: "circle" | "triangle" | "rectangle" | "pentagon" | "star";
  confidence: number;
  boundingBox: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  center: Point;
  area: number;
}

export interface DetectionResult {
  shapes: DetectedShape[];
  processingTime: number;
  imageWidth: number;
  imageHeight: number;
}

// connected component = group of foreground pixels
interface Component {
  pixels: Point[];
  area: number;
}

// --- image processing helpers ---

function toGrayscale(imageData: ImageData): Uint8Array {
  const { data, width, height } = imageData;
  const gray = new Uint8Array(width * height);
  for (let i = 0; i < gray.length; i++) {
    const offset = i * 4;
    gray[i] = 0.299 * data[offset] + 0.587 * data[offset + 1] + 0.114 * data[offset + 2];
  }
  return gray;
}

function toBinary(gray: Uint8Array, threshold: number): Uint8Array {
  const binary = new Uint8Array(gray.length);
  for (let i = 0; i < gray.length; i++) {
    binary[i] = gray[i] < threshold ? 1 : 0;
  }
  return binary;
}

// flood fill using BFS to find connected foreground regions
function findConnectedComponents(binary: Uint8Array, w: number, h: number): Component[] {
  const visited = new Uint8Array(binary.length);
  const components: Component[] = [];
  const minArea = 40; // ignore tiny blobs from anti-aliasing etc

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (binary[idx] === 0 || visited[idx]) continue;

      // BFS flood fill (using index pointer instead of shift for perf)
      const queue: Point[] = [{ x, y }];
      let qi = 0;
      visited[idx] = 1;
      const pixels: Point[] = [];

      while (qi < queue.length) {
        const p = queue[qi++];
        pixels.push(p);

        // 8-connectivity neighbors
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = p.x + dx;
            const ny = p.y + dy;
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            const ni = ny * w + nx;
            if (binary[ni] === 1 && !visited[ni]) {
              visited[ni] = 1;
              queue.push({ x: nx, y: ny });
            }
          }
        }
      }

      if (pixels.length >= minArea) {
        components.push({ pixels, area: pixels.length });
      }
    }
  }
  return components;
}

// Moore neighborhood contour tracing
// walks the boundary of a component clockwise
function traceContour(component: Component, w: number, h: number): Point[] {
  // build a quick lookup set for the component pixels
  const pixelSet = new Set<string>();
  let startPixel = component.pixels[0];
  for (const p of component.pixels) {
    pixelSet.add(`${p.x},${p.y}`);
    // find topmost then leftmost pixel as start
    if (p.y < startPixel.y || (p.y === startPixel.y && p.x < startPixel.x)) {
      startPixel = p;
    }
  }

  // 8 directions clockwise starting from right: E, SE, S, SW, W, NW, N, NE
  const dx = [1, 1, 0, -1, -1, -1, 0, 1];
  const dy = [0, 1, 1, 1, 0, -1, -1, -1];

  const contour: Point[] = [];
  let current = startPixel;
  // start searching from the direction "above" (NW = dir 5) since we know the start is the topmost pixel
  let dir = 6; // start looking from North

  const maxSteps = component.pixels.length * 4; // safety limit
  let steps = 0;

  do {
    contour.push(current);
    // backtrack direction: turn around and go one step clockwise
    let searchDir = (dir + 5) % 8; // equivalent to dir - 3 mod 8

    let found = false;
    for (let i = 0; i < 8; i++) {
      const checkDir = (searchDir + i) % 8;
      const nx = current.x + dx[checkDir];
      const ny = current.y + dy[checkDir];

      if (nx >= 0 && nx < w && ny >= 0 && ny < h && pixelSet.has(`${nx},${ny}`)) {
        current = { x: nx, y: ny };
        dir = checkDir;
        found = true;
        break;
      }
    }

    if (!found) break;
    steps++;
  } while ((current.x !== startPixel.x || current.y !== startPixel.y) && steps < maxSteps);

  return contour;
}

// Ramer-Douglas-Peucker line simplification
function douglasPeucker(points: Point[], epsilon: number): Point[] {
  if (points.length <= 2) return points;

  // find the point furthest from the line between first and last
  let maxDist = 0;
  let maxIdx = 0;
  const start = points[0];
  const end = points[points.length - 1];

  for (let i = 1; i < points.length - 1; i++) {
    const d = perpendicularDist(points[i], start, end);
    if (d > maxDist) {
      maxDist = d;
      maxIdx = i;
    }
  }

  if (maxDist > epsilon) {
    const left = douglasPeucker(points.slice(0, maxIdx + 1), epsilon);
    const right = douglasPeucker(points.slice(maxIdx), epsilon);
    return left.slice(0, -1).concat(right);
  } else {
    return [start, end];
  }
}

function perpendicularDist(point: Point, lineStart: Point, lineEnd: Point): number {
  const dx = lineEnd.x - lineStart.x;
  const dy = lineEnd.y - lineStart.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq === 0) {
    // start and end are the same point
    return Math.sqrt((point.x - lineStart.x) ** 2 + (point.y - lineStart.y) ** 2);
  }
  const num = Math.abs(dy * point.x - dx * point.y + lineEnd.x * lineStart.y - lineEnd.y * lineStart.x);
  return num / Math.sqrt(lenSq);
}

// --- geometry helpers ---

function computeCentroid(points: Point[]): Point {
  let cx = 0, cy = 0;
  for (const p of points) {
    cx += p.x;
    cy += p.y;
  }
  return { x: cx / points.length, y: cy / points.length };
}

function distanceBetween(a: Point, b: Point): number {
  return Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2);
}

// angle at vertex b in triangle a-b-c (in degrees)
function angleBetween(a: Point, b: Point, c: Point): number {
  const ba = { x: a.x - b.x, y: a.y - b.y };
  const bc = { x: c.x - b.x, y: c.y - b.y };
  const dot = ba.x * bc.x + ba.y * bc.y;
  const cross = ba.x * bc.y - ba.y * bc.x;
  let angle = Math.atan2(Math.abs(cross), dot);
  return angle * (180 / Math.PI);
}

// check how circular a contour is by looking at radius variation
function circularityCheck(contour: Point[]): { isCircle: boolean; cv: number; meanRadius: number } {
  const center = computeCentroid(contour);
  let sumR = 0;
  const radii: number[] = [];

  for (const p of contour) {
    const r = distanceBetween(p, center);
    radii.push(r);
    sumR += r;
  }

  const meanR = sumR / radii.length;
  let variance = 0;
  for (const r of radii) {
    variance += (r - meanR) ** 2;
  }
  variance /= radii.length;
  const stddev = Math.sqrt(variance);
  const cv = stddev / meanR; // coefficient of variation

  return { isCircle: cv < 0.10, cv, meanRadius: meanR };
}

// check for alternating long-short radius pattern (star shape)
function checkStarPattern(vertices: Point[]): { isStar: boolean; ratio: number } {
  const center = computeCentroid(vertices);
  const radii = vertices.map(v => distanceBetween(v, center));

  // split into even/odd indexed vertices
  const evens: number[] = [];
  const odds: number[] = [];
  for (let i = 0; i < radii.length; i++) {
    if (i % 2 === 0) evens.push(radii[i]);
    else odds.push(radii[i]);
  }

  const avgEven = evens.reduce((s, v) => s + v, 0) / evens.length;
  const avgOdd = odds.reduce((s, v) => s + v, 0) / odds.length;

  // one group should be the outer tips, the other the inner valleys
  const outerR = Math.max(avgEven, avgOdd);
  const innerR = Math.min(avgEven, avgOdd);
  const ratio = innerR / outerR;

  // stars typically have ratio between 0.3 and 0.55
  const isStar = ratio > 0.25 && ratio < 0.60 && outerR > innerR * 1.4;
  return { isStar, ratio };
}

// --- shape classification ---

interface ClassificationResult {
  type: DetectedShape["type"];
  confidence: number;
}

function classifyShape(
  simplified: Point[],
  contour: Point[],
  componentArea: number
): ClassificationResult | null {
  const vertexCount = simplified.length;

  // too few vertices = noise or a line
  if (vertexCount <= 2) return null;

  // Triangle
  if (vertexCount === 3) {
    // validate angles aren't degenerate
    let confidence = 0.92;
    const angles = [
      angleBetween(simplified[2], simplified[0], simplified[1]),
      angleBetween(simplified[0], simplified[1], simplified[2]),
      angleBetween(simplified[1], simplified[2], simplified[0]),
    ];
    const allValid = angles.every(a => a > 10 && a < 170);
    if (!allValid) confidence = 0.6;
    if (componentArea < 200) confidence -= 0.1;
    return { type: "triangle", confidence };
  }

  // Rectangle (4 vertices)
  if (vertexCount === 4) {
    let confidence = 0.93;
    // check if angles are roughly 90 degrees
    const angles: number[] = [];
    for (let i = 0; i < 4; i++) {
      const a = simplified[(i + 3) % 4];
      const b = simplified[i];
      const c = simplified[(i + 1) % 4];
      angles.push(angleBetween(a, b, c));
    }
    const avgAngleDiff = angles.reduce((sum, a) => sum + Math.abs(a - 90), 0) / 4;
    if (avgAngleDiff > 15) confidence = 0.75;
    else if (avgAngleDiff > 8) confidence = 0.85;
    if (componentArea < 200) confidence -= 0.1;
    return { type: "rectangle", confidence };
  }

  // Pentagon (5 vertices)
  if (vertexCount === 5) {
    let confidence = 0.88;
    // check regularity - edge lengths should be similar
    const edgeLengths: number[] = [];
    for (let i = 0; i < 5; i++) {
      edgeLengths.push(distanceBetween(simplified[i], simplified[(i + 1) % 5]));
    }
    const meanEdge = edgeLengths.reduce((s, v) => s + v, 0) / 5;
    const edgeVariance = edgeLengths.reduce((s, v) => s + (v - meanEdge) ** 2, 0) / 5;
    const edgeCv = Math.sqrt(edgeVariance) / meanEdge;

    if (edgeCv > 0.3) confidence = 0.72;
    else if (edgeCv > 0.15) confidence = 0.80;

    // also make sure it's not a star fragment - check for concavities
    const starCheck = checkStarPattern(simplified);
    if (starCheck.isStar) {
      return { type: "star", confidence: 0.70 };
    }

    return { type: "pentagon", confidence };
  }

  // Star (expect around 10 vertices for a 5-pointed star)
  if (vertexCount >= 8 && vertexCount <= 12) {
    const starCheck = checkStarPattern(simplified);
    if (starCheck.isStar) {
      let confidence = 0.85;
      if (vertexCount === 10) confidence = 0.90;
      if (starCheck.ratio < 0.30 || starCheck.ratio > 0.55) confidence -= 0.05;
      return { type: "star", confidence };
    }

    // might be a circle with many vertices
    const circCheck = circularityCheck(contour);
    if (circCheck.isCircle) {
      let confidence = circCheck.cv < 0.05 ? 0.95 : 0.85;
      return { type: "circle", confidence };
    }
  }

  // Circle (many vertices, roughly equidistant from center)
  if (vertexCount > 6) {
    const circCheck = circularityCheck(contour);
    if (circCheck.isCircle) {
      let confidence = circCheck.cv < 0.05 ? 0.95 : 0.85;
      return { type: "circle", confidence };
    }
  }

  // Fallback: try re-simplifying with different epsilon
  // 6 vertices might be a pentagon with an extra point
  if (vertexCount === 6) {
    // check if dropping one vertex makes it a pentagon
    let confidence = 0.72;

    // also check for star or circle
    const starCheck = checkStarPattern(simplified);
    if (starCheck.isStar) return { type: "star", confidence: 0.70 };

    const circCheck = circularityCheck(contour);
    if (circCheck.isCircle) return { type: "circle", confidence: 0.80 };

    // probably a rough pentagon
    return { type: "pentagon", confidence };
  }

  if (vertexCount === 7) {
    // could be a rough circle or pentagon
    const circCheck = circularityCheck(contour);
    if (circCheck.isCircle) return { type: "circle", confidence: 0.80 };
    return { type: "pentagon", confidence: 0.65 };
  }

  // for anything with lots of vertices, check circularity
  if (vertexCount > 12) {
    const circCheck = circularityCheck(contour);
    if (circCheck.isCircle) {
      return { type: "circle", confidence: circCheck.cv < 0.05 ? 0.95 : 0.85 };
    }
  }

  // TODO: handle more edge cases as they come up
  return null;
}

// compute bounding box, center, and area for a detected shape
function computeShapeMetrics(
  contour: Point[],
  simplified: Point[],
  component: Component,
  shapeType: DetectedShape["type"]
): { boundingBox: DetectedShape["boundingBox"]; center: Point; area: number } {
  // bounding box from contour
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of contour) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }

  const boundingBox = {
    x: minX,
    y: minY,
    width: maxX - minX,
    height: maxY - minY,
  };

  let center: Point;
  let area: number;

  if (shapeType === "circle") {
    center = computeCentroid(contour);
    const meanRadius = contour.reduce((sum, p) => sum + distanceBetween(p, center), 0) / contour.length;
    area = Math.PI * meanRadius * meanRadius;
  } else {
    // use pixel count for area (more accurate than shoelace for rasterized shapes)
    area = component.area;

    // centroid from simplified polygon vertices
    if (simplified.length >= 3) {
      // shoelace centroid
      let cx = 0, cy = 0, signedArea = 0;
      const n = simplified.length;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        const cross = simplified[i].x * simplified[j].y - simplified[j].x * simplified[i].y;
        signedArea += cross;
        cx += (simplified[i].x + simplified[j].x) * cross;
        cy += (simplified[i].y + simplified[j].y) * cross;
      }
      signedArea /= 2;
      if (Math.abs(signedArea) > 0.001) {
        cx /= (6 * signedArea);
        cy /= (6 * signedArea);
        center = { x: cx, y: cy };
      } else {
        center = computeCentroid(simplified);
      }
    } else {
      center = computeCentroid(contour);
    }
  }

  return { boundingBox, center, area };
}

export class ShapeDetector {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
  }

  /**
   * Main detection pipeline:
   * grayscale -> binary threshold -> connected components -> contour trace -> simplify -> classify
   */
  async detectShapes(imageData: ImageData): Promise<DetectionResult> {
    const startTime = performance.now();
    const { width, height } = imageData;
    const shapes: DetectedShape[] = [];

    // step 1: convert to grayscale
    const gray = toGrayscale(imageData);

    // step 2: binary threshold (shapes are black on white bg)
    const binary = toBinary(gray, 128);

    // step 3: find connected components via flood fill
    const components = findConnectedComponents(binary, width, height);

    // step 4-6: for each component, trace contour -> simplify -> classify
    for (const comp of components) {
      const contour = traceContour(comp, width, height);
      if (contour.length < 10) continue; // too small to be meaningful

      // compute perimeter to set epsilon for Douglas-Peucker
      let perimeter = 0;
      for (let i = 0; i < contour.length; i++) {
        const next = contour[(i + 1) % contour.length];
        perimeter += distanceBetween(contour[i], next);
      }

      // try initial epsilon
      let epsilon = perimeter * 0.015;
      let simplified = douglasPeucker(contour, epsilon);

      // try to get a cleaner result if vertex count is weird
      let classification = classifyShape(simplified, contour, comp.area);

      // if initial classification failed, try adjusting epsilon
      if (!classification) {
        // try a slightly larger epsilon (smoother)
        const simplified2 = douglasPeucker(contour, perimeter * 0.025);
        classification = classifyShape(simplified2, contour, comp.area);
        if (classification) {
          simplified = simplified2;
          classification.confidence -= 0.05; // small penalty for re-simplification
        }
      }

      if (!classification) {
        // try smaller epsilon (more detail)
        const simplified3 = douglasPeucker(contour, perimeter * 0.008);
        classification = classifyShape(simplified3, contour, comp.area);
        if (classification) {
          simplified = simplified3;
          classification.confidence -= 0.05;
        }
      }

      if (!classification) continue;

      const metrics = computeShapeMetrics(contour, simplified, comp, classification.type);

      shapes.push({
        type: classification.type,
        confidence: Math.max(0.1, Math.min(1.0, classification.confidence)),
        boundingBox: metrics.boundingBox,
        center: metrics.center,
        area: metrics.area,
      });
    }

    const processingTime = performance.now() - startTime;

    return {
      shapes,
      processingTime,
      imageWidth: width,
      imageHeight: height,
    };
  }

  loadImage(file: File): Promise<ImageData> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        this.canvas.width = img.width;
        this.canvas.height = img.height;
        this.ctx.drawImage(img, 0, 0);
        const imageData = this.ctx.getImageData(0, 0, img.width, img.height);
        resolve(imageData);
      };
      img.onerror = reject;
      img.src = URL.createObjectURL(file);
    });
  }
}

class ShapeDetectionApp {
  private detector: ShapeDetector;
  private imageInput: HTMLInputElement;
  private resultsDiv: HTMLDivElement;
  private testImagesDiv: HTMLDivElement;
  private evaluateButton: HTMLButtonElement;
  private evaluationResultsDiv: HTMLDivElement;
  private selectionManager: SelectionManager;
  private evaluationManager: EvaluationManager;

  constructor() {
    const canvas = document.getElementById(
      "originalCanvas"
    ) as HTMLCanvasElement;
    this.detector = new ShapeDetector(canvas);

    this.imageInput = document.getElementById("imageInput") as HTMLInputElement;
    this.resultsDiv = document.getElementById("results") as HTMLDivElement;
    this.testImagesDiv = document.getElementById(
      "testImages"
    ) as HTMLDivElement;
    this.evaluateButton = document.getElementById(
      "evaluateButton"
    ) as HTMLButtonElement;
    this.evaluationResultsDiv = document.getElementById(
      "evaluationResults"
    ) as HTMLDivElement;

    this.selectionManager = new SelectionManager();
    this.evaluationManager = new EvaluationManager(
      this.detector,
      this.evaluateButton,
      this.evaluationResultsDiv
    );

    this.setupEventListeners();
    this.loadTestImages().catch(console.error);
  }

  private setupEventListeners(): void {
    this.imageInput.addEventListener("change", async (event) => {
      const file = (event.target as HTMLInputElement).files?.[0];
      if (file) {
        await this.processImage(file);
      }
    });

    this.evaluateButton.addEventListener("click", async () => {
      const selectedImages = this.selectionManager.getSelectedImages();
      await this.evaluationManager.runSelectedEvaluation(selectedImages);
    });
  }

  private async processImage(file: File): Promise<void> {
    try {
      this.resultsDiv.innerHTML = "<p>Processing...</p>";

      const imageData = await this.detector.loadImage(file);
      const results = await this.detector.detectShapes(imageData);

      this.displayResults(results);
    } catch (error) {
      this.resultsDiv.innerHTML = `<p>Error: ${error}</p>`;
    }
  }

  private displayResults(results: DetectionResult): void {
    const { shapes, processingTime } = results;

    let html = `
      <p><strong>Processing Time:</strong> ${processingTime.toFixed(2)}ms</p>
      <p><strong>Shapes Found:</strong> ${shapes.length}</p>
    `;

    if (shapes.length > 0) {
      html += "<h4>Detected Shapes:</h4><ul>";
      shapes.forEach((shape) => {
        html += `
          <li>
            <strong>${
              shape.type.charAt(0).toUpperCase() + shape.type.slice(1)
            }</strong><br>
            Confidence: ${(shape.confidence * 100).toFixed(1)}%<br>
            Center: (${shape.center.x.toFixed(1)}, ${shape.center.y.toFixed(
          1
        )})<br>
            Area: ${shape.area.toFixed(1)}px²
          </li>
        `;
      });
      html += "</ul>";
    } else {
      html +=
        "<p>No shapes detected. Please implement the detection algorithm.</p>";
    }

    this.resultsDiv.innerHTML = html;
  }

  private async loadTestImages(): Promise<void> {
    try {
      const module = await import("./test-images-data.js");
      const testImages = module.testImages;
      const imageNames = module.getAllTestImageNames();

      let html =
        '<h4>Click to upload your own image or use test images for detection. Right-click test images to select/deselect for evaluation:</h4><div class="evaluation-controls"><button id="selectAllBtn">Select All</button><button id="deselectAllBtn">Deselect All</button><span class="selection-info">0 images selected</span></div><div class="test-images-grid">';

      // Add upload functionality as first grid item
      html += `
        <div class="test-image-item upload-item" onclick="triggerFileUpload()">
          <div class="upload-icon">📁</div>
          <div class="upload-text">Upload Image</div>
          <div class="upload-subtext">Click to select file</div>
        </div>
      `;

      imageNames.forEach((imageName) => {
        const dataUrl = testImages[imageName as keyof typeof testImages];
        const displayName = imageName
          .replace(/[_-]/g, " ")
          .replace(/\.(svg|png)$/i, "");
        html += `
          <div class="test-image-item" data-image="${imageName}" 
               onclick="loadTestImage('${imageName}', '${dataUrl}')" 
               oncontextmenu="toggleImageSelection(event, '${imageName}')">
            <img src="${dataUrl}" alt="${imageName}">
            <div>${displayName}</div>
          </div>
        `;
      });

      html += "</div>";
      this.testImagesDiv.innerHTML = html;

      this.selectionManager.setupSelectionControls();

      (window as any).loadTestImage = async (name: string, dataUrl: string) => {
        try {
          const response = await fetch(dataUrl);
          const blob = await response.blob();
          const file = new File([blob], name, { type: "image/svg+xml" });

          const imageData = await this.detector.loadImage(file);
          const results = await this.detector.detectShapes(imageData);
          this.displayResults(results);

          console.log(`Loaded test image: ${name}`);
        } catch (error) {
          console.error("Error loading test image:", error);
        }
      };

      (window as any).toggleImageSelection = (
        event: MouseEvent,
        imageName: string
      ) => {
        event.preventDefault();
        this.selectionManager.toggleImageSelection(imageName);
      };

      // Add upload functionality
      (window as any).triggerFileUpload = () => {
        this.imageInput.click();
      };
    } catch (error) {
      this.testImagesDiv.innerHTML = `
        <p>Test images not available. Run 'node convert-svg-to-png.js' to generate test image data.</p>
        <p>SVG files are available in the test-images/ directory.</p>
      `;
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  new ShapeDetectionApp();
});
