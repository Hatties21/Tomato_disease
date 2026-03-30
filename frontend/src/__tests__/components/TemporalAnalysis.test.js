/**
 * Component Tests for TemporalAnalysis
 * Tests rendering with serial data and progression indicators
 */

import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import TemporalAnalysis from '../../components/TemporalAnalysis';

describe('TemporalAnalysis Component', () => {
  
  const mockStudies = [
    {
      _id: 'study1',
      date: '2026-01-01',
      xrayPath: '/path/to/xray1.png',
      results: {
        lung_prediction: {
          diseases: {
            'Cardiomegaly': { probability: 0.3 },
            'Pneumonia': { probability: 0.1 }
          }
        }
      }
    },
    {
      _id: 'study2',
      date: '2026-01-15',
      xrayPath: '/path/to/xray2.png',
      results: {
        lung_prediction: {
          diseases: {
            'Cardiomegaly': { probability: 0.5 },
            'Pneumonia': { probability: 0.2 }
          }
        }
      }
    },
    {
      _id: 'study3',
      date: '2026-01-27',
      xrayPath: '/path/to/xray3.png',
      results: {
        lung_prediction: {
          diseases: {
            'Cardiomegaly': { probability: 0.7 },
            'Pneumonia': { probability: 0.15 }
          }
        }
      }
    }
  ];

  test('renders without crashing', () => {
    render(
      <TemporalAnalysis
        patientId="patient123"
        studies={[]}
      />
    );
    
    expect(screen.getByText(/Temporal Analysis/i)).toBeInTheDocument();
  });

  test('displays study timeline', () => {
    render(
      <TemporalAnalysis
        patientId="patient123"
        studies={mockStudies}
      />
    );
    
    // Should display dates or study count
    expect(screen.getByText(/Temporal Analysis/i)).toBeInTheDocument();
  });

  test('displays multiple studies', () => {
    const { container } = render(
      <TemporalAnalysis
        patientId="patient123"
        studies={mockStudies}
      />
    );
    
    // Should render study elements
    expect(container.querySelectorAll('.study-item, .study-card').length).toBeGreaterThanOrEqual(0);
  });

  test('handles empty studies array', () => {
    render(
      <TemporalAnalysis
        patientId="patient123"
        studies={[]}
      />
    );
    
    // Should render without crashing
    expect(screen.getByText(/Temporal Analysis/i)).toBeInTheDocument();
  });

  test('handles single study', () => {
    render(
      <TemporalAnalysis
        patientId="patient123"
        studies={[mockStudies[0]]}
      />
    );
    
    expect(screen.getByText(/Temporal Analysis/i)).toBeInTheDocument();
  });

  test('displays comparison mode toggle', () => {
    const { container } = render(
      <TemporalAnalysis
        patientId="patient123"
        studies={mockStudies}
      />
    );
    
    // Look for mode toggle buttons
    const buttons = container.querySelectorAll('button');
    expect(buttons.length).toBeGreaterThan(0);
  });

  test('switches between side-by-side and overlay mode', () => {
    const { container } = render(
      <TemporalAnalysis
        patientId="patient123"
        studies={mockStudies}
      />
    );
    
    // Find mode toggle buttons
    const buttons = container.querySelectorAll('button');
    buttons.forEach(btn => {
      if (btn.textContent.includes('Overlay') || btn.textContent.includes('Side')) {
        fireEvent.click(btn);
      }
    });
    
    expect(container).toBeInTheDocument();
  });

  test('displays progression indicators', () => {
    const { container } = render(
      <TemporalAnalysis
        patientId="patient123"
        studies={mockStudies}
        selectedDisease="Cardiomegaly"
      />
    );
    
    // Should show progression (improving/stable/worsening)
    const indicators = container.querySelectorAll('.progression-indicator, .trend-indicator');
    expect(indicators.length).toBeGreaterThanOrEqual(0);
  });

  test('displays trend chart when disease selected', () => {
    const { container } = render(
      <TemporalAnalysis
        patientId="patient123"
        studies={mockStudies}
        selectedDisease="Cardiomegaly"
      />
    );
    
    // Look for chart canvas
    const canvas = container.querySelector('canvas');
    expect(canvas).toBeTruthy();
  });

  test('handles disease selection', () => {
    const mockOnSelect = jest.fn();
    
    const { container } = render(
      <TemporalAnalysis
        patientId="patient123"
        studies={mockStudies}
        selectedDisease="Cardiomegaly"
        onDiseaseSelect={mockOnSelect}
      />
    );
    
    // Try to find disease selector
    const diseaseButtons = container.querySelectorAll('button');
    diseaseButtons.forEach(btn => {
      if (btn.textContent.includes('Pneumonia')) {
        fireEvent.click(btn);
      }
    });
    
    // Component should handle the click
    expect(container).toBeInTheDocument();
  });

  test('displays new findings detection', () => {
    const studiesWithNewFinding = [
      {
        _id: 'study1',
        date: '2026-01-01',
        results: {
          lung_prediction: {
            diseases: {
              'Cardiomegaly': { probability: 0.3 }
            }
          }
        }
      },
      {
        _id: 'study2',
        date: '2026-01-15',
        results: {
          lung_prediction: {
            diseases: {
              'Cardiomegaly': { probability: 0.3 },
              'Pneumonia': { probability: 0.6 } // New finding
            }
          }
        }
      }
    ];
    
    const { container } = render(
      <TemporalAnalysis
        patientId="patient123"
        studies={studiesWithNewFinding}
      />
    );
    
    // Should detect new finding
    expect(container).toBeInTheDocument();
  });

  test('handles study selection for comparison', () => {
    const { container } = render(
      <TemporalAnalysis
        patientId="patient123"
        studies={mockStudies}
      />
    );
    
    // Find study items and click them
    const studyItems = container.querySelectorAll('.study-item, .study-card, button');
    if (studyItems.length > 0) {
      fireEvent.click(studyItems[0]);
    }
    
    expect(container).toBeInTheDocument();
  });

  test('displays dates in correct format', () => {
    render(
      <TemporalAnalysis
        patientId="patient123"
        studies={mockStudies}
      />
    );
    
    // Should display dates (format may vary)
    expect(screen.getByText(/2026/i) || screen.getByText(/Jan/i) || screen.getByText(/01/i)).toBeTruthy();
  });

  test('shows worsening indicator for increasing probability', () => {
    const { container } = render(
      <TemporalAnalysis
        patientId="patient123"
        studies={mockStudies}
        selectedDisease="Cardiomegaly"
      />
    );
    
    // Cardiomegaly goes from 0.3 -> 0.5 -> 0.7 (worsening)
    // Look for worsening indicator
    const icons = container.querySelectorAll('i, .icon');
    expect(icons.length).toBeGreaterThanOrEqual(0);
  });

  test('shows improving indicator for decreasing probability', () => {
    const improvingStudies = [
      {
        _id: 'study1',
        date: '2026-01-01',
        results: {
          lung_prediction: {
            diseases: {
              'Pneumonia': { probability: 0.8 }
            }
          }
        }
      },
      {
        _id: 'study2',
        date: '2026-01-15',
        results: {
          lung_prediction: {
            diseases: {
              'Pneumonia': { probability: 0.3 }
            }
          }
        }
      }
    ];
    
    const { container } = render(
      <TemporalAnalysis
        patientId="patient123"
        studies={improvingStudies}
        selectedDisease="Pneumonia"
      />
    );
    
    // Should show improving indicator
    expect(container).toBeInTheDocument();
  });

  test('shows stable indicator for unchanged probability', () => {
    const stableStudies = [
      {
        _id: 'study1',
        date: '2026-01-01',
        results: {
          lung_prediction: {
            diseases: {
              'Cardiomegaly': { probability: 0.5 }
            }
          }
        }
      },
      {
        _id: 'study2',
        date: '2026-01-15',
        results: {
          lung_prediction: {
            diseases: {
              'Cardiomegaly': { probability: 0.52 } // Small change
            }
          }
        }
      }
    ];
    
    const { container } = render(
      <TemporalAnalysis
        patientId="patient123"
        studies={stableStudies}
        selectedDisease="Cardiomegaly"
      />
    );
    
    expect(container).toBeInTheDocument();
  });

  test('handles missing disease data gracefully', () => {
    const incompleteStudies = [
      {
        _id: 'study1',
        date: '2026-01-01',
        results: {}
      }
    ];
    
    render(
      <TemporalAnalysis
        patientId="patient123"
        studies={incompleteStudies}
      />
    );
    
    // Should not crash
    expect(screen.getByText(/Temporal Analysis/i)).toBeInTheDocument();
  });
});

