/**
 * Colormap utilities for medical heatmap visualization
 * 
 * Provides smooth color gradients for professional medical imaging:
 * - Jet: Blue → Cyan → Green → Yellow → Red (medical standard)
 * - Hot: Black → Red → Orange → Yellow → White
 * - Viridis: Purple → Blue → Green → Yellow (colorblind-friendly)
 * - Turbo: Blue → Cyan → Green → Yellow → Orange → Red (improved jet)
 * 
 * Requirements: 12.1, 12.2, 12.3, 12.4, 12.6
 */

/**
 * Jet colormap (medical standard)
 * Smooth gradient: Blue → Cyan → Green → Yellow → Red
 * 
 * @param {number} value - Normalized value (0.0 to 1.0)
 * @returns {Object} RGB color {r, g, b} (0-255)
 */
export const jetColormap = (value) => {
  // Clamp value to [0, 1]
  value = Math.max(0, Math.min(1, value));
  
  // Jet colormap formula
  const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * value - 3)));
  const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * value - 2)));
  const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * value - 1)));
  
  return {
    r: Math.round(r * 255),
    g: Math.round(g * 255),
    b: Math.round(b * 255)
  };
};

/**
 * Hot colormap
 * Smooth gradient: Black → Red → Orange → Yellow → White
 * 
 * @param {number} value - Normalized value (0.0 to 1.0)
 * @returns {Object} RGB color {r, g, b} (0-255)
 */
export const hotColormap = (value) => {
  // Clamp value to [0, 1]
  value = Math.max(0, Math.min(1, value));
  
  let r, g, b;
  
  if (value < 0.33) {
    // Black → Red
    r = value / 0.33;
    g = 0;
    b = 0;
  } else if (value < 0.66) {
    // Red → Yellow
    r = 1;
    g = (value - 0.33) / 0.33;
    b = 0;
  } else {
    // Yellow → White
    r = 1;
    g = 1;
    b = (value - 0.66) / 0.34;
  }
  
  return {
    r: Math.round(r * 255),
    g: Math.round(g * 255),
    b: Math.round(b * 255)
  };
};

/**
 * Viridis colormap (colorblind-friendly)
 * Smooth gradient: Purple → Blue → Green → Yellow
 * 
 * @param {number} value - Normalized value (0.0 to 1.0)
 * @returns {Object} RGB color {r, g, b} (0-255)
 */
export const viridisColormap = (value) => {
  // Clamp value to [0, 1]
  value = Math.max(0, Math.min(1, value));
  
  // Viridis lookup table (10 key colors)
  const viridisLUT = [
    [68, 1, 84],      // 0.0 - Dark purple
    [72, 40, 120],    // 0.1
    [62, 73, 137],    // 0.2 - Blue
    [49, 104, 142],   // 0.3
    [38, 130, 142],   // 0.4 - Cyan
    [31, 158, 137],   // 0.5 - Teal
    [53, 183, 121],   // 0.6 - Green
    [110, 206, 88],   // 0.7
    [181, 222, 43],   // 0.8 - Yellow-green
    [253, 231, 37]    // 0.9 - Yellow
  ];
  
  // Interpolate between colors
  const index = value * (viridisLUT.length - 1);
  const lowerIndex = Math.floor(index);
  const upperIndex = Math.ceil(index);
  const fraction = index - lowerIndex;
  
  const lowerColor = viridisLUT[lowerIndex];
  const upperColor = viridisLUT[upperIndex];
  
  const r = lowerColor[0] + (upperColor[0] - lowerColor[0]) * fraction;
  const g = lowerColor[1] + (upperColor[1] - lowerColor[1]) * fraction;
  const b = lowerColor[2] + (upperColor[2] - lowerColor[2]) * fraction;
  
  return {
    r: Math.round(r),
    g: Math.round(g),
    b: Math.round(b)
  };
};

/**
 * Turbo colormap (improved jet)
 * Smooth gradient: Blue → Cyan → Green → Yellow → Orange → Red
 * Better perceptual uniformity than jet
 * 
 * @param {number} value - Normalized value (0.0 to 1.0)
 * @returns {Object} RGB color {r, g, b} (0-255)
 */
export const turboColormap = (value) => {
  // Clamp value to [0, 1]
  value = Math.max(0, Math.min(1, value));
  
  // Turbo colormap approximation using sine waves
  const r = Math.sin(Math.PI * (value * 0.75 + 0.25)) * 127.5 + 127.5;
  const g = Math.sin(Math.PI * (value * 0.75 + 0.5)) * 127.5 + 127.5;
  const b = Math.sin(Math.PI * (value * 0.75)) * 127.5 + 127.5;
  
  return {
    r: Math.round(Math.max(0, Math.min(255, r))),
    g: Math.round(Math.max(0, Math.min(255, g))),
    b: Math.round(Math.max(0, Math.min(255, b)))
  };
};

/**
 * Get colormap function by name
 * 
 * @param {string} name - Colormap name ('jet', 'hot', 'viridis', 'turbo')
 * @returns {Function} Colormap function
 */
export const getColormap = (name) => {
  const colormaps = {
    jet: jetColormap,
    hot: hotColormap,
    viridis: viridisColormap,
    turbo: turboColormap
  };
  
  return colormaps[name] || jetColormap;
};

/**
 * Generate color scale legend as data URL
 * Creates a horizontal gradient bar showing the colormap
 * 
 * @param {Function} colormap - Colormap function
 * @param {number} width - Legend width in pixels (default: 300)
 * @param {number} height - Legend height in pixels (default: 30)
 * @returns {string} Data URL of the legend image
 */
export const generateColorScaleLegend = (colormap, width = 300, height = 30) => {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  
  const ctx = canvas.getContext('2d');
  
  // Draw gradient
  for (let x = 0; x < width; x++) {
    const value = x / width;
    const color = colormap(value);
    ctx.fillStyle = `rgb(${color.r}, ${color.g}, ${color.b})`;
    ctx.fillRect(x, 0, 1, height);
  }
  
  return canvas.toDataURL();
};

/**
 * Get colormap name display label
 * 
 * @param {string} name - Colormap name
 * @returns {string} Display label
 */
export const getColormapLabel = (name) => {
  const labels = {
    jet: 'Jet (Medical Standard)',
    hot: 'Hot (Black-Red-Yellow)',
    viridis: 'Viridis (Colorblind-Friendly)',
    turbo: 'Turbo (Improved Jet)'
  };
  
  return labels[name] || name;
};

/**
 * Get all available colormap names
 * 
 * @returns {Array<string>} Array of colormap names
 */
export const getAvailableColormaps = () => {
  return ['jet', 'hot', 'viridis', 'turbo'];
};

/**
 * Apply colormap to a 2D array of values
 * 
 * @param {Array<Array<number>>} data - 2D array of normalized values (0-1)
 * @param {Function} colormap - Colormap function
 * @returns {ImageData} ImageData object for canvas
 */
export const applyColormapToData = (data, colormap, width, height) => {
  const imageData = new ImageData(width, height);
  
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const index = (y * width + x) * 4;
      const value = data[y]?.[x] || 0;
      
      const color = colormap(value);
      imageData.data[index] = color.r;
      imageData.data[index + 1] = color.g;
      imageData.data[index + 2] = color.b;
      imageData.data[index + 3] = value > 0 ? 255 : 0; // Alpha
    }
  }
  
  return imageData;
};

/**
 * Test colormap smoothness
 * Generates test data to verify gradient is smooth
 * 
 * @param {Function} colormap - Colormap function to test
 * @param {number} steps - Number of steps to test (default: 100)
 * @returns {Object} Test results
 */
export const testColormapSmoothness = (colormap, steps = 100) => {
  const colors = [];
  let maxDiff = 0;
  
  for (let i = 0; i <= steps; i++) {
    const value = i / steps;
    colors.push(colormap(value));
  }
  
  // Check gradient smoothness
  for (let i = 1; i < colors.length; i++) {
    const diff = Math.abs(colors[i].r - colors[i-1].r) +
                 Math.abs(colors[i].g - colors[i-1].g) +
                 Math.abs(colors[i].b - colors[i-1].b);
    maxDiff = Math.max(maxDiff, diff);
  }
  
  return {
    smooth: maxDiff < 50, // Threshold for smoothness
    maxDiff,
    colors
  };
};

// Export default colormap
export default {
  jetColormap,
  hotColormap,
  viridisColormap,
  turboColormap,
  getColormap,
  generateColorScaleLegend,
  getColormapLabel,
  getAvailableColormaps,
  applyColormapToData,
  testColormapSmoothness
};
