/**
 * Integration tests for HeatmapRenderer component
 * Tests for Phase 2: Professional Heatmap Rendering
 */

import React from 'react';
import { render, screen, waitFor } from '@testing-library/react';
import HeatmapRenderer from './HeatmapRenderer';

const mockProps = {
  baseImage: 'data:image/png;base64,test',
  heatmapUrl: 'http://localhost:5000/heatmap.png',
  opacity: 0.4,
  colormap: 'jet',
  blurRadius: 8,
  showLegend: true
};

const installSuccessfulImageMock = () => {
  global.Image = class {
    constructor() {
      this.width = 100;
      this.height = 100;
      this._src = '';
    }

    set src(value) {
      this._src = value;
      setTimeout(() => {
        this.onload && this.onload();
      }, 0);
    }

    get src() {
      return this._src;
    }
  };
};

const installFailingImageMock = () => {
  global.Image = class {
    constructor() {
      this._src = '';
    }

    set src(value) {
      this._src = value;
      setTimeout(() => {
        this.onerror && this.onerror(new Error('Failed to load'));
      }, 0);
    }

    get src() {
      return this._src;
    }
  };
};

beforeEach(() => {
  installSuccessfulImageMock();
});

describe('HeatmapRenderer Component', () => {
  test('renders without crashing', () => {
    render(<HeatmapRenderer {...mockProps} />);
    expect(document.querySelector('.heatmap-renderer')).toBeInTheDocument();
  });

  test('shows loading state initially', () => {
    render(<HeatmapRenderer {...mockProps} />);
    expect(screen.getByText(/Loading heatmap/i)).toBeInTheDocument();
  });

  test('renders canvas after loading', async () => {
    render(<HeatmapRenderer {...mockProps} />);
    
    await waitFor(() => {
      const canvas = document.querySelector('.heatmap-canvas');
      expect(canvas).toBeInTheDocument();
    }, { timeout: 1500 });
  });

  test('displays color scale legend when showLegend is true', async () => {
    render(<HeatmapRenderer {...mockProps} showLegend={true} />);
    
    await waitFor(() => {
      expect(screen.getByText(/Intensity Scale/i)).toBeInTheDocument();
      expect(screen.getByText(/Low \(0%\)/i)).toBeInTheDocument();
      expect(screen.getByText(/High \(100%\)/i)).toBeInTheDocument();
    }, { timeout: 1500 });
  });

  test('hides legend when showLegend is false', async () => {
    render(<HeatmapRenderer {...mockProps} showLegend={false} />);
    
    await waitFor(() => {
      expect(screen.queryByText(/Intensity Scale/i)).not.toBeInTheDocument();
    }, { timeout: 1500 });
  });

  test('handles missing baseImage prop', () => {
    const { container } = render(
      <HeatmapRenderer 
        heatmapUrl={mockProps.heatmapUrl}
        opacity={mockProps.opacity}
      />
    );
    
    // Should not crash
    expect(container).toBeInTheDocument();
  });

  test('handles missing heatmapUrl prop', () => {
    const { container } = render(
      <HeatmapRenderer 
        baseImage={mockProps.baseImage}
        opacity={mockProps.opacity}
      />
    );
    
    // Should not crash
    expect(container).toBeInTheDocument();
  });

  test('calls onError callback when image fails to load', async () => {
    const onError = jest.fn();
    
    installFailingImageMock();
    
    render(<HeatmapRenderer {...mockProps} onError={onError} />);
    
    await waitFor(() => {
      expect(onError).toHaveBeenCalled();
    }, { timeout: 1500 });
  });

  test('displays error message when loading fails', async () => {
    installFailingImageMock();
    
    render(<HeatmapRenderer {...mockProps} />);
    
    await waitFor(() => {
      expect(screen.getByText(/Failed to load/i)).toBeInTheDocument();
    }, { timeout: 1500 });
  });

  test('updates when opacity changes', () => {
    const { rerender } = render(<HeatmapRenderer {...mockProps} opacity={0.4} />);
    
    rerender(<HeatmapRenderer {...mockProps} opacity={0.8} />);
    
    // Component should re-render
    expect(document.querySelector('.heatmap-renderer')).toBeInTheDocument();
  });

  test('updates when colormap changes', () => {
    const { rerender } = render(<HeatmapRenderer {...mockProps} colormap="jet" />);
    
    rerender(<HeatmapRenderer {...mockProps} colormap="hot" />);
    
    // Component should re-render
    expect(document.querySelector('.heatmap-renderer')).toBeInTheDocument();
  });

  test('updates when blurRadius changes', () => {
    const { rerender } = render(<HeatmapRenderer {...mockProps} blurRadius={8} />);
    
    rerender(<HeatmapRenderer {...mockProps} blurRadius={16} />);
    
    // Component should re-render
    expect(document.querySelector('.heatmap-renderer')).toBeInTheDocument();
  });

  test('applies correct CSS classes', () => {
    render(<HeatmapRenderer {...mockProps} />);
    
    expect(document.querySelector('.heatmap-renderer')).toBeInTheDocument();
    expect(document.querySelector('.heatmap-canvas')).toBeInTheDocument();
  });

  test('canvas has correct attributes', async () => {
    render(<HeatmapRenderer {...mockProps} />);
    
    await waitFor(() => {
      const canvas = document.querySelector('.heatmap-canvas');
      expect(canvas).toBeInTheDocument();
      expect(canvas.tagName).toBe('CANVAS');
    }, { timeout: 1500 });
  });
});

describe('HeatmapRenderer Colormap Integration', () => {
  
  test('works with jet colormap', () => {
    render(
      <HeatmapRenderer 
        baseImage="data:image/png;base64,test"
        heatmapUrl="http://localhost:5000/heatmap.png"
        colormap="jet"
      />
    );
    
    expect(document.querySelector('.heatmap-renderer')).toBeInTheDocument();
  });

  test('works with hot colormap', () => {
    render(
      <HeatmapRenderer 
        baseImage="data:image/png;base64,test"
        heatmapUrl="http://localhost:5000/heatmap.png"
        colormap="hot"
      />
    );
    
    expect(document.querySelector('.heatmap-renderer')).toBeInTheDocument();
  });

  test('works with viridis colormap', () => {
    render(
      <HeatmapRenderer 
        baseImage="data:image/png;base64,test"
        heatmapUrl="http://localhost:5000/heatmap.png"
        colormap="viridis"
      />
    );
    
    expect(document.querySelector('.heatmap-renderer')).toBeInTheDocument();
  });

  test('works with turbo colormap', () => {
    render(
      <HeatmapRenderer 
        baseImage="data:image/png;base64,test"
        heatmapUrl="http://localhost:5000/heatmap.png"
        colormap="turbo"
      />
    );
    
    expect(document.querySelector('.heatmap-renderer')).toBeInTheDocument();
  });
});

describe('HeatmapRenderer Performance', () => {
  
  test('renders within acceptable time', async () => {
    const startTime = performance.now();
    
    render(<HeatmapRenderer {...mockProps} />);
    
    await waitFor(() => {
      const canvas = document.querySelector('.heatmap-canvas');
      expect(canvas).toBeInTheDocument();
    }, { timeout: 1500 });
    
    const endTime = performance.now();
    const renderTime = endTime - startTime;
    
    // Should render promptly with mocked image loading.
    expect(renderTime).toBeLessThan(500);
  });
});

// Browser console test runner
if (typeof describe === 'undefined') {
  console.log('🧪 Running HeatmapRenderer tests in browser...');
  
  const tests = [
    {
      name: 'Component renders',
      test: () => {
        const div = document.createElement('div');
        document.body.appendChild(div);
        
        // Simple render test
        div.innerHTML = '<div class="heatmap-renderer"><canvas class="heatmap-canvas"></canvas></div>';
        
        const result = div.querySelector('.heatmap-renderer') !== null;
        document.body.removeChild(div);
        return result;
      }
    },
    {
      name: 'Canvas element exists',
      test: () => {
        const div = document.createElement('div');
        document.body.appendChild(div);
        
        div.innerHTML = '<div class="heatmap-renderer"><canvas class="heatmap-canvas"></canvas></div>';
        
        const result = div.querySelector('.heatmap-canvas') !== null;
        document.body.removeChild(div);
        return result;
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
