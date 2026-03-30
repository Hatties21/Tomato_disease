/**
 * Unit tests for coordinate mapping function
 * Tests for Phase 1: Bounding Box Rendering
 */

/**
 * Map bounding box coordinates from model space to display space
 * (Copied from XrayViewer.jsx for testing)
 */
const mapBboxToDisplay = (bbox, modelSize, displaySize) => {
  const [x_min, y_min, x_max, y_max] = bbox;
  
  // Calculate scale factors
  const scaleX = displaySize.width / modelSize.width;
  const scaleY = displaySize.height / modelSize.height;
  
  // Apply scaling
  const mappedBbox = [
    x_min * scaleX,
    y_min * scaleY,
    x_max * scaleX,
    y_max * scaleY
  ];
  
  // Clamp to valid ranges
  const clampedBbox = [
    Math.max(0, Math.min(displaySize.width, mappedBbox[0])),
    Math.max(0, Math.min(displaySize.height, mappedBbox[1])),
    Math.max(0, Math.min(displaySize.width, mappedBbox[2])),
    Math.max(0, Math.min(displaySize.height, mappedBbox[3]))
  ];
  
  return clampedBbox;
};

describe('Coordinate Mapping', () => {
  test('maps bbox correctly from model to display (same size)', () => {
    const bbox = [100, 100, 200, 200]; // Model space (640x640)
    const modelSize = { width: 640, height: 640 };
    const displaySize = { width: 640, height: 640 };
    
    const mapped = mapBboxToDisplay(bbox, modelSize, displaySize);
    
    expect(mapped[0]).toBe(100);
    expect(mapped[1]).toBe(100);
    expect(mapped[2]).toBe(200);
    expect(mapped[3]).toBe(200);
  });
  
  test('maps bbox correctly with upscaling', () => {
    const bbox = [100, 100, 200, 200]; // Model space (640x640)
    const modelSize = { width: 640, height: 640 };
    const displaySize = { width: 1024, height: 1024 };
    
    const mapped = mapBboxToDisplay(bbox, modelSize, displaySize);
    
    expect(mapped[0]).toBe(160); // 100 * (1024/640) = 160
    expect(mapped[1]).toBe(160);
    expect(mapped[2]).toBe(320); // 200 * (1024/640) = 320
    expect(mapped[3]).toBe(320);
  });
  
  test('handles aspect ratio differences', () => {
    const bbox = [100, 100, 200, 200];
    const modelSize = { width: 640, height: 640 };
    const displaySize = { width: 800, height: 600 };
    
    const mapped = mapBboxToDisplay(bbox, modelSize, displaySize);
    
    expect(mapped[0]).toBe(125); // 100 * (800/640) = 125
    expect(mapped[1]).toBe(93.75); // 100 * (600/640) = 93.75
    expect(mapped[2]).toBe(250); // 200 * (800/640) = 250
    expect(mapped[3]).toBe(187.5); // 200 * (600/640) = 187.5
  });
  
  test('clamps coordinates to valid ranges (out of bounds)', () => {
    const bbox = [500, 500, 700, 700]; // Will exceed bounds when scaled
    const modelSize = { width: 640, height: 640 };
    const displaySize = { width: 1024, height: 1024 };
    
    const mapped = mapBboxToDisplay(bbox, modelSize, displaySize);
    
    expect(mapped[0]).toBe(800); // 500 * 1.6 = 800
    expect(mapped[1]).toBe(800);
    expect(mapped[2]).toBe(1024); // 700 * 1.6 = 1120, clamped to 1024
    expect(mapped[3]).toBe(1024);
  });
  
  test('clamps negative coordinates to zero', () => {
    const bbox = [-50, -50, 100, 100]; // Negative coords (shouldn't happen but handle it)
    const modelSize = { width: 640, height: 640 };
    const displaySize = { width: 640, height: 640 };
    
    const mapped = mapBboxToDisplay(bbox, modelSize, displaySize);
    
    expect(mapped[0]).toBe(0); // Clamped to 0
    expect(mapped[1]).toBe(0);
    expect(mapped[2]).toBe(100);
    expect(mapped[3]).toBe(100);
  });
  
  test('handles downscaling', () => {
    const bbox = [100, 100, 200, 200];
    const modelSize = { width: 640, height: 640 };
    const displaySize = { width: 320, height: 320 }; // Half size
    
    const mapped = mapBboxToDisplay(bbox, modelSize, displaySize);
    
    expect(mapped[0]).toBe(50); // 100 * 0.5 = 50
    expect(mapped[1]).toBe(50);
    expect(mapped[2]).toBe(100); // 200 * 0.5 = 100
    expect(mapped[3]).toBe(100);
  });
  
  test('handles zero-width or zero-height bboxes', () => {
    const bbox = [100, 100, 100, 100]; // Zero width/height
    const modelSize = { width: 640, height: 640 };
    const displaySize = { width: 1024, height: 1024 };
    
    const mapped = mapBboxToDisplay(bbox, modelSize, displaySize);
    
    expect(mapped[0]).toBe(160);
    expect(mapped[1]).toBe(160);
    expect(mapped[2]).toBe(160); // Same as x_min
    expect(mapped[3]).toBe(160); // Same as y_min
  });
});

// Run tests
if (typeof describe === 'undefined') {
  // Simple test runner for browser console
  console.log('Running coordinate mapping tests...');
  
  const tests = [
    {
      name: 'Same size',
      bbox: [100, 100, 200, 200],
      modelSize: { width: 640, height: 640 },
      displaySize: { width: 640, height: 640 },
      expected: [100, 100, 200, 200]
    },
    {
      name: 'Upscaling',
      bbox: [100, 100, 200, 200],
      modelSize: { width: 640, height: 640 },
      displaySize: { width: 1024, height: 1024 },
      expected: [160, 160, 320, 320]
    },
    {
      name: 'Aspect ratio',
      bbox: [100, 100, 200, 200],
      modelSize: { width: 640, height: 640 },
      displaySize: { width: 800, height: 600 },
      expected: [125, 93.75, 250, 187.5]
    }
  ];
  
  tests.forEach(test => {
    const result = mapBboxToDisplay(test.bbox, test.modelSize, test.displaySize);
    const passed = JSON.stringify(result) === JSON.stringify(test.expected);
    console.log(`${passed ? '✅' : '❌'} ${test.name}:`, result);
  });
}
