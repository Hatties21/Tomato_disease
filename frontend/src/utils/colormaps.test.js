/**
 * Unit tests for colormap functions
 * Tests for Phase 2: Professional Heatmap Rendering
 */

import {
  jetColormap,
  hotColormap,
  viridisColormap,
  turboColormap,
  getColormap,
  generateColorScaleLegend,
  getColormapLabel,
  getAvailableColormaps,
  testColormapSmoothness
} from './colormaps';

describe('Colormap Functions', () => {
  
  describe('jetColormap', () => {
    test('returns valid RGB values for value 0.0', () => {
      const color = jetColormap(0.0);
      expect(color.r).toBeGreaterThanOrEqual(0);
      expect(color.r).toBeLessThanOrEqual(255);
      expect(color.g).toBeGreaterThanOrEqual(0);
      expect(color.g).toBeLessThanOrEqual(255);
      expect(color.b).toBeGreaterThanOrEqual(0);
      expect(color.b).toBeLessThanOrEqual(255);
    });

    test('returns valid RGB values for value 0.5', () => {
      const color = jetColormap(0.5);
      expect(color.r).toBeGreaterThanOrEqual(0);
      expect(color.r).toBeLessThanOrEqual(255);
      expect(color.g).toBeGreaterThanOrEqual(0);
      expect(color.g).toBeLessThanOrEqual(255);
      expect(color.b).toBeGreaterThanOrEqual(0);
      expect(color.b).toBeLessThanOrEqual(255);
    });

    test('returns valid RGB values for value 1.0', () => {
      const color = jetColormap(1.0);
      expect(color.r).toBeGreaterThanOrEqual(0);
      expect(color.r).toBeLessThanOrEqual(255);
      expect(color.g).toBeGreaterThanOrEqual(0);
      expect(color.g).toBeLessThanOrEqual(255);
      expect(color.b).toBeGreaterThanOrEqual(0);
      expect(color.b).toBeLessThanOrEqual(255);
    });

    test('gradient is smooth (no sudden jumps)', () => {
      const colors = [];
      for (let i = 0; i <= 10; i++) {
        colors.push(jetColormap(i / 10));
      }
      
      // Check that colors change gradually
      for (let i = 1; i < colors.length; i++) {
        const diff = Math.abs(colors[i].r - colors[i-1].r) +
                     Math.abs(colors[i].g - colors[i-1].g) +
                     Math.abs(colors[i].b - colors[i-1].b);
        expect(diff).toBeLessThan(210); // No sudden jumps at coarse sampling
      }
    });

    test('clamps values outside [0, 1] range', () => {
      const colorNegative = jetColormap(-0.5);
      const colorAbove = jetColormap(1.5);
      
      expect(colorNegative.r).toBeGreaterThanOrEqual(0);
      expect(colorNegative.r).toBeLessThanOrEqual(255);
      expect(colorAbove.r).toBeGreaterThanOrEqual(0);
      expect(colorAbove.r).toBeLessThanOrEqual(255);
    });
  });

  describe('hotColormap', () => {
    test('returns valid RGB values', () => {
      const color = hotColormap(0.5);
      expect(color.r).toBeGreaterThanOrEqual(0);
      expect(color.r).toBeLessThanOrEqual(255);
      expect(color.g).toBeGreaterThanOrEqual(0);
      expect(color.g).toBeLessThanOrEqual(255);
      expect(color.b).toBeGreaterThanOrEqual(0);
      expect(color.b).toBeLessThanOrEqual(255);
    });

    test('starts with black (low values)', () => {
      const color = hotColormap(0.0);
      expect(color.r).toBe(0);
      expect(color.g).toBe(0);
      expect(color.b).toBe(0);
    });

    test('ends with white (high values)', () => {
      const color = hotColormap(1.0);
      expect(color.r).toBe(255);
      expect(color.g).toBe(255);
      expect(color.b).toBe(255);
    });

    test('has red in middle range', () => {
      const color = hotColormap(0.33);
      expect(color.r).toBeGreaterThan(200); // Should be mostly red
      expect(color.g).toBeLessThan(50);
      expect(color.b).toBeLessThan(50);
    });
  });

  describe('viridisColormap', () => {
    test('returns valid RGB values', () => {
      const color = viridisColormap(0.5);
      expect(color.r).toBeGreaterThanOrEqual(0);
      expect(color.r).toBeLessThanOrEqual(255);
      expect(color.g).toBeGreaterThanOrEqual(0);
      expect(color.g).toBeLessThanOrEqual(255);
      expect(color.b).toBeGreaterThanOrEqual(0);
      expect(color.b).toBeLessThanOrEqual(255);
    });

    test('interpolates between lookup table values', () => {
      const color1 = viridisColormap(0.0);
      const color2 = viridisColormap(0.5);
      const color3 = viridisColormap(1.0);
      
      // Colors should be different
      expect(color1.r).not.toBe(color2.r);
      expect(color2.r).not.toBe(color3.r);
    });
  });

  describe('turboColormap', () => {
    test('returns valid RGB values', () => {
      const color = turboColormap(0.5);
      expect(color.r).toBeGreaterThanOrEqual(0);
      expect(color.r).toBeLessThanOrEqual(255);
      expect(color.g).toBeGreaterThanOrEqual(0);
      expect(color.g).toBeLessThanOrEqual(255);
      expect(color.b).toBeGreaterThanOrEqual(0);
      expect(color.b).toBeLessThanOrEqual(255);
    });

    test('produces smooth gradient', () => {
      const colors = [];
      for (let i = 0; i <= 20; i++) {
        colors.push(turboColormap(i / 20));
      }
      
      // Check smoothness
      for (let i = 1; i < colors.length; i++) {
        const diff = Math.abs(colors[i].r - colors[i-1].r) +
                     Math.abs(colors[i].g - colors[i-1].g) +
                     Math.abs(colors[i].b - colors[i-1].b);
        expect(diff).toBeLessThan(150);
      }
    });
  });

  describe('getColormap', () => {
    test('returns jet colormap by default', () => {
      const colormap = getColormap('unknown');
      expect(colormap).toBe(jetColormap);
    });

    test('returns correct colormap for each name', () => {
      expect(getColormap('jet')).toBe(jetColormap);
      expect(getColormap('hot')).toBe(hotColormap);
      expect(getColormap('viridis')).toBe(viridisColormap);
      expect(getColormap('turbo')).toBe(turboColormap);
    });
  });

  describe('generateColorScaleLegend', () => {
    test('generates data URL', () => {
      const legend = generateColorScaleLegend(jetColormap);
      expect(legend).toMatch(/^data:image\/png;base64,/);
    });

    test('respects custom dimensions', () => {
      const legend = generateColorScaleLegend(jetColormap, 200, 40);
      expect(legend).toBeTruthy();
      expect(typeof legend).toBe('string');
    });
  });

  describe('getColormapLabel', () => {
    test('returns correct labels', () => {
      expect(getColormapLabel('jet')).toBe('Jet');
      expect(getColormapLabel('hot')).toBe('Hot (Black-Red-Yellow)');
      expect(getColormapLabel('viridis')).toBe('Viridis (Colorblind-Friendly)');
      expect(getColormapLabel('turbo')).toBe('Turbo (Improved Jet)');
    });

    test('returns name for unknown colormap', () => {
      expect(getColormapLabel('unknown')).toBe('unknown');
    });
  });

  describe('getAvailableColormaps', () => {
    test('returns array of colormap names', () => {
      const colormaps = getAvailableColormaps();
      expect(Array.isArray(colormaps)).toBe(true);
      expect(colormaps).toContain('jet');
      expect(colormaps).toContain('hot');
      expect(colormaps).toContain('viridis');
      expect(colormaps).toContain('turbo');
    });

    test('returns 4 colormaps', () => {
      const colormaps = getAvailableColormaps();
      expect(colormaps.length).toBe(4);
    });
  });

  describe('testColormapSmoothness', () => {
    test('jet colormap is smooth', () => {
      const result = testColormapSmoothness(jetColormap);
      expect(result.smooth).toBe(true);
      expect(result.maxDiff).toBeLessThan(50);
    });

    test('hot colormap is smooth', () => {
      const result = testColormapSmoothness(hotColormap);
      expect(result.smooth).toBe(true);
    });

    test('viridis colormap is smooth', () => {
      const result = testColormapSmoothness(viridisColormap);
      expect(result.smooth).toBe(true);
    });

    test('turbo colormap is smooth', () => {
      const result = testColormapSmoothness(turboColormap);
      expect(result.smooth).toBe(true);
    });

    test('returns color array', () => {
      const result = testColormapSmoothness(jetColormap, 10);
      expect(result.colors.length).toBe(11); // 0 to 10 inclusive
    });
  });

  describe('Color Gradient Continuity', () => {
    test('all colormaps have at least 256 distinct colors', () => {
      const colormaps = [jetColormap, hotColormap, viridisColormap, turboColormap];
      
      colormaps.forEach(colormap => {
        const colors = new Set();
        for (let i = 0; i < 256; i++) {
          const color = colormap(i / 255);
          const colorKey = `${color.r},${color.g},${color.b}`;
          colors.add(colorKey);
        }
        
        // Should have many distinct colors (smooth gradient)
        expect(colors.size).toBeGreaterThan(200);
      });
    });
  });
});

// Browser console test runner
if (typeof describe === 'undefined') {
  console.log('🧪 Running colormap tests in browser...');
  
  const tests = [
    {
      name: 'Jet colormap at 0.0',
      test: () => {
        const color = jetColormap(0.0);
        return color.r >= 0 && color.r <= 255 &&
               color.g >= 0 && color.g <= 255 &&
               color.b >= 0 && color.b <= 255;
      }
    },
    {
      name: 'Jet colormap at 0.5',
      test: () => {
        const color = jetColormap(0.5);
        return color.r >= 0 && color.r <= 255;
      }
    },
    {
      name: 'Hot colormap starts with black',
      test: () => {
        const color = hotColormap(0.0);
        return color.r === 0 && color.g === 0 && color.b === 0;
      }
    },
    {
      name: 'Hot colormap ends with white',
      test: () => {
        const color = hotColormap(1.0);
        return color.r === 255 && color.g === 255 && color.b === 255;
      }
    },
    {
      name: 'Jet gradient is smooth',
      test: () => {
        const result = testColormapSmoothness(jetColormap);
        return result.smooth;
      }
    },
    {
      name: 'Get colormap by name',
      test: () => {
        return getColormap('jet') === jetColormap;
      }
    },
    {
      name: 'Generate legend',
      test: () => {
        const legend = generateColorScaleLegend(jetColormap);
        return legend.startsWith('data:image/png;base64,');
      }
    }
  ];
  
  let passed = 0;
  let failed = 0;
  
  tests.forEach(({ name, test }) => {
    try {
      if (test()) {
        console.log(`✅ ${name}`);
        passed++;
      } else {
        console.log(`❌ ${name}`);
        failed++;
      }
    } catch (err) {
      console.log(`❌ ${name}:`, err.message);
      failed++;
    }
  });
  
  console.log(`\n📊 Results: ${passed} passed, ${failed} failed`);
}
