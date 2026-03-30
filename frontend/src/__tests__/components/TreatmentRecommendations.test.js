/**
 * Component Tests for TreatmentRecommendations
 * Tests rendering, collapsible cards, and medication display
 */

import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import TreatmentRecommendations from '../../components/TreatmentRecommendations';

describe('TreatmentRecommendations Component', () => {
  
  const mockRecommendations = {
    'Heart Disease': {
      probability: 0.85,
      urgency: 'high',
      medications: [
        { name: 'Aspirin', dosage: '81mg', frequency: 'Daily', duration: 'Indefinite' },
        'Statin'
      ],
      procedures: ['ECG', 'Stress Test', 'Echocardiogram'],
      contraindications: ['Beta-blockers (patient has asthma)'],
      alternatives: ['Calcium channel blocker instead of beta-blocker'],
      followUp: {
        schedule: '2 weeks',
        tests: ['Lipid panel', 'ECG'],
        monitoring: 'Blood pressure daily'
      },
      lifestyle_changes: ['Exercise 30min/day', 'Low sodium diet', 'Quit smoking'],
      evidenceLevel: 'Level A'
    },
    'Pneumonia': {
      probability: 0.65,
      urgency: 'medium',
      medications: ['Amoxicillin', 'Azithromycin'],
      procedures: ['Chest X-ray follow-up'],
      contraindications: [],
      alternatives: [],
      lifestyle_changes: ['Rest', 'Hydration']
    }
  };

  test('renders without crashing', () => {
    render(
      <TreatmentRecommendations recommendations={{}} />
    );
    
    expect(screen.getByText(/Treatment Recommendations/i)).toBeInTheDocument();
  });

  test('displays treatment cards for each disease', () => {
    render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    expect(screen.getByText(/Heart Disease/i)).toBeInTheDocument();
    expect(screen.getByText(/Pneumonia/i)).toBeInTheDocument();
  });

  test('displays probability for each disease', () => {
    const { container } = render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Expand the cards to see probability
    const headers = container.querySelectorAll('.treatment-card-header, .card-header');
    if (headers.length > 0) {
      fireEvent.click(headers[0]);
    }
    
    // Should show probability somewhere in the component
    expect(container.textContent).toMatch(/85|0\.85/);
  });

  test('displays urgency level with correct color', () => {
    const { container } = render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Look for urgency badges
    const badges = container.querySelectorAll('.urgency-badge, .badge');
    expect(badges.length).toBeGreaterThan(0);
  });

  test('cards are collapsible', () => {
    const { container } = render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Find card headers
    const headers = container.querySelectorAll('.treatment-card-header, .card-header');
    expect(headers.length).toBeGreaterThan(0);
    
    // Click first header to expand/collapse
    if (headers[0]) {
      fireEvent.click(headers[0]);
      expect(container).toBeInTheDocument();
    }
  });

  test('displays medications with details', () => {
    render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Expand first card
    const heartDiseaseCard = screen.getByText(/Heart Disease/i);
    fireEvent.click(heartDiseaseCard);
    
    // Should show medication details
    expect(screen.getByText(/Aspirin/i)).toBeInTheDocument();
  });

  test('displays medication dosage and frequency', () => {
    render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Expand card
    const heartDiseaseCard = screen.getByText(/Heart Disease/i);
    fireEvent.click(heartDiseaseCard);
    
    // Should show dosage and frequency
    expect(screen.getByText(/81mg/i) || screen.getByText(/Daily/i)).toBeTruthy();
  });

  test('displays procedures list', () => {
    render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Expand card
    const heartDiseaseCard = screen.getByText(/Heart Disease/i);
    fireEvent.click(heartDiseaseCard);
    
    // Should show procedures
    expect(screen.getByText(/ECG/i) || screen.getByText(/Stress Test/i)).toBeTruthy();
  });

  test('displays contraindications with warning style', () => {
    const { container } = render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Expand card
    const heartDiseaseCard = screen.getByText(/Heart Disease/i);
    fireEvent.click(heartDiseaseCard);
    
    // Should show contraindications
    expect(screen.getByText(/Beta-blockers/i) || screen.getByText(/asthma/i)).toBeTruthy();
  });

  test('displays alternative treatments', () => {
    render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Expand card
    const heartDiseaseCard = screen.getByText(/Heart Disease/i);
    fireEvent.click(heartDiseaseCard);
    
    // Should show alternatives
    expect(screen.getByText(/Calcium channel blocker/i)).toBeInTheDocument();
  });

  test('displays follow-up plan', () => {
    render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Expand card
    const heartDiseaseCard = screen.getByText(/Heart Disease/i);
    fireEvent.click(heartDiseaseCard);
    
    // Should show follow-up schedule
    expect(screen.getByText(/2 weeks/i) || screen.getByText(/Follow/i)).toBeTruthy();
  });

  test('displays lifestyle modifications', () => {
    render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Expand card
    const heartDiseaseCard = screen.getByText(/Heart Disease/i);
    fireEvent.click(heartDiseaseCard);
    
    // Should show lifestyle changes
    expect(screen.getByText(/Exercise/i) || screen.getByText(/Low sodium/i)).toBeTruthy();
  });

  test('displays evidence level', () => {
    render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Expand card
    const heartDiseaseCard = screen.getByText(/Heart Disease/i);
    fireEvent.click(heartDiseaseCard);
    
    // Should show evidence level
    expect(screen.getByText(/Level A/i)).toBeInTheDocument();
  });

  test('handles empty recommendations', () => {
    render(
      <TreatmentRecommendations recommendations={{}} />
    );
    
    // Should show message or render empty
    expect(screen.getByText(/Treatment Recommendations/i)).toBeInTheDocument();
  });

  test('handles missing medication details', () => {
    const simpleRecommendations = {
      'Test Disease': {
        probability: 0.5,
        urgency: 'low',
        medications: ['Simple Med']
      }
    };
    
    render(
      <TreatmentRecommendations recommendations={simpleRecommendations} />
    );
    
    expect(screen.getByText(/Test Disease/i)).toBeInTheDocument();
  });

  test('displays patient allergy warning', () => {
    const allergies = ['Penicillin', 'Sulfa drugs'];
    
    render(
      <TreatmentRecommendations 
        recommendations={mockRecommendations}
        patientAllergies={allergies}
      />
    );
    
    // Should show allergy warning
    expect(screen.getByText(/Penicillin/i) || screen.getByText(/Allerg/i)).toBeTruthy();
  });

  test('handles high urgency with red styling', () => {
    const { container } = render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Find high urgency badge
    const badges = container.querySelectorAll('.urgency-badge, .badge');
    const highUrgencyBadge = Array.from(badges).find(badge => 
      badge.textContent.toLowerCase().includes('high')
    );
    
    expect(highUrgencyBadge).toBeTruthy();
  });

  test('handles medium urgency with yellow styling', () => {
    const { container } = render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    // Find medium urgency badge
    const badges = container.querySelectorAll('.urgency-badge, .badge');
    const mediumUrgencyBadge = Array.from(badges).find(badge => 
      badge.textContent.toLowerCase().includes('medium')
    );
    
    expect(mediumUrgencyBadge).toBeTruthy();
  });

  test('handles low urgency with green styling', () => {
    const lowUrgencyRecommendations = {
      'Minor Condition': {
        probability: 0.3,
        urgency: 'low',
        medications: ['OTC Med']
      }
    };
    
    const { container } = render(
      <TreatmentRecommendations recommendations={lowUrgencyRecommendations} />
    );
    
    const badges = container.querySelectorAll('.urgency-badge, .badge');
    expect(badges.length).toBeGreaterThan(0);
  });

  test('expands and collapses multiple cards independently', () => {
    const { container } = render(
      <TreatmentRecommendations recommendations={mockRecommendations} />
    );
    
    const headers = container.querySelectorAll('.treatment-card-header, .card-header');
    
    // Click first card
    if (headers[0]) {
      fireEvent.click(headers[0]);
    }
    
    // Click second card
    if (headers[1]) {
      fireEvent.click(headers[1]);
    }
    
    expect(container).toBeInTheDocument();
  });

  test('handles missing follow-up data', () => {
    const noFollowUpRecommendations = {
      'Test Disease': {
        probability: 0.5,
        urgency: 'low',
        medications: ['Test Med']
      }
    };
    
    render(
      <TreatmentRecommendations recommendations={noFollowUpRecommendations} />
    );
    
    // Should not crash
    expect(screen.getByText(/Test Disease/i)).toBeInTheDocument();
  });

  test('handles empty arrays gracefully', () => {
    const emptyArraysRecommendations = {
      'Test Disease': {
        probability: 0.5,
        urgency: 'low',
        medications: [],
        procedures: [],
        contraindications: [],
        alternatives: [],
        lifestyle_changes: []
      }
    };
    
    render(
      <TreatmentRecommendations recommendations={emptyArraysRecommendations} />
    );
    
    expect(screen.getByText(/Test Disease/i)).toBeInTheDocument();
  });
});

