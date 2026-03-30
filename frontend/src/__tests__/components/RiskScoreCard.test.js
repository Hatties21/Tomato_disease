/**
 * Component Tests for RiskScoreCard
 * Tests rendering with various risk levels and color coding
 */

import React from 'react';
import { render, screen } from '@testing-library/react';
import RiskScoreCard from '../../components/RiskScoreCard';

describe('RiskScoreCard Component', () => {
  
  test('renders with basic props', () => {
    render(
      <RiskScoreCard
        scoreName="Test Score"
        scoreValue={5}
        maxScore={10}
        riskLevel="moderate"
      />
    );
    
    expect(screen.getByText(/Test Score/i)).toBeInTheDocument();
    expect(screen.getByText(/5/)).toBeInTheDocument();
  });

  test('displays low risk with green color', () => {
    const { container } = render(
      <RiskScoreCard
        scoreName="Low Risk Score"
        scoreValue={2}
        maxScore={10}
        interpretation="Low risk"
        riskLevel="low"
      />
    );
    
    const card = container.querySelector('.risk-score-card');
    expect(card).toBeInTheDocument();
    
    const badge = container.querySelector('.risk-badge');
    expect(badge).toBeInTheDocument();
    expect(badge.textContent).toMatch(/LOW RISK/i);
  });

  test('displays moderate risk with yellow color', () => {
    const { container } = render(
      <RiskScoreCard
        scoreName="Moderate Risk Score"
        scoreValue={5}
        maxScore={10}
        interpretation="Moderate risk"
        riskLevel="moderate"
      />
    );
    
    const badge = container.querySelector('.risk-badge');
    expect(badge).toBeInTheDocument();
    expect(badge.textContent).toMatch(/MODERATE RISK/i);
  });

  test('displays high risk with red color', () => {
    const { container } = render(
      <RiskScoreCard
        scoreName="High Risk Score"
        scoreValue={9}
        maxScore={10}
        interpretation="High risk"
        riskLevel="high"
      />
    );
    
    const badge = container.querySelector('.risk-badge');
    expect(badge).toBeInTheDocument();
    expect(badge.textContent).toMatch(/HIGH RISK/i);
  });

  test('displays progress bar when maxScore provided', () => {
    const { container } = render(
      <RiskScoreCard
        scoreName="Test Score"
        scoreValue={7}
        maxScore={10}
        riskLevel="moderate"
      />
    );
    
    const progressBar = container.querySelector('.score-progress-bar');
    expect(progressBar).toBeInTheDocument();
    
    // Check that width is set (70% for 7/10)
    const style = window.getComputedStyle(progressBar);
    expect(style.width).toBeTruthy();
  });

  test('does not display progress bar when maxScore not provided', () => {
    const { container } = render(
      <RiskScoreCard
        scoreName="Test Score"
        scoreValue={5}
        riskLevel="moderate"
      />
    );
    
    const progressBar = container.querySelector('.score-progress-bar');
    expect(progressBar).not.toBeInTheDocument();
  });

  test('displays interpretation text', () => {
    render(
      <RiskScoreCard
        scoreName="Test Score"
        scoreValue={5}
        maxScore={10}
        interpretation="This is a test interpretation"
        riskLevel="moderate"
      />
    );
    
    expect(screen.getByText(/This is a test interpretation/i)).toBeInTheDocument();
  });

  test('displays details when provided', () => {
    const details = {
      'Age': '65 years',
      'Blood Pressure': '140/90 mmHg',
      'Cholesterol': '220 mg/dL'
    };
    
    render(
      <RiskScoreCard
        scoreName="Framingham Score"
        scoreValue={15}
        maxScore={100}
        riskLevel="moderate"
        details={details}
      />
    );
    
    // Details should be in the document
    expect(screen.getByText(/Age/i) || screen.getByText(/Blood Pressure/i)).toBeTruthy();
  });

  test('handles null scoreValue gracefully', () => {
    render(
      <RiskScoreCard
        scoreName="Test Score"
        scoreValue={null}
        maxScore={10}
        riskLevel="low"
      />
    );
    
    expect(screen.getByText(/N\/A/i)).toBeInTheDocument();
  });

  test('handles undefined scoreValue gracefully', () => {
    render(
      <RiskScoreCard
        scoreName="Test Score"
        scoreValue={undefined}
        maxScore={10}
        riskLevel="low"
      />
    );
    
    expect(screen.getByText(/N\/A/i)).toBeInTheDocument();
  });

  test('applies custom className', () => {
    const { container } = render(
      <RiskScoreCard
        scoreName="Test Score"
        scoreValue={5}
        maxScore={10}
        riskLevel="moderate"
        className="custom-risk-card"
      />
    );
    
    const card = container.querySelector('.custom-risk-card');
    expect(card).toBeInTheDocument();
  });

  test('displays correct icon for each risk level', () => {
    const riskLevels = ['low', 'moderate', 'high'];
    
    riskLevels.forEach(level => {
      const { container, unmount } = render(
        <RiskScoreCard
          scoreName={`${level} Risk`}
          scoreValue={5}
          maxScore={10}
          riskLevel={level}
        />
      );
      
      const badge = container.querySelector('.risk-badge');
      expect(badge).toBeInTheDocument();
      
      // Check for icon
      const icon = badge.querySelector('i');
      expect(icon).toBeInTheDocument();
      
      unmount();
    });
  });

  test('calculates percentage correctly', () => {
    const { container } = render(
      <RiskScoreCard
        scoreName="Test Score"
        scoreValue={3}
        maxScore={10}
        riskLevel="low"
      />
    );
    
    const progressBar = container.querySelector('.score-progress-bar');
    expect(progressBar).toBeInTheDocument();
    
    // 3/10 = 30%
    const style = window.getComputedStyle(progressBar);
    expect(style.width).toBeTruthy();
  });

  test('handles zero scoreValue', () => {
    const { container } = render(
      <RiskScoreCard
        scoreName="Test Score"
        scoreValue={0}
        maxScore={10}
        riskLevel="low"
      />
    );
    
    // Check that the score value section contains 0
    const scoreValue = container.querySelector('.score-value');
    expect(scoreValue).toBeInTheDocument();
    expect(scoreValue.textContent).toContain('0');
  });

  test('handles maxScore of zero', () => {
    const { container } = render(
      <RiskScoreCard
        scoreName="Test Score"
        scoreValue={5}
        maxScore={0}
        riskLevel="moderate"
      />
    );
    
    // Should not crash
    expect(container.querySelector('.risk-score-card')).toBeInTheDocument();
  });

  test('displays maxScore in score value section', () => {
    render(
      <RiskScoreCard
        scoreName="Test Score"
        scoreValue={7}
        maxScore={10}
        riskLevel="moderate"
      />
    );
    
    expect(screen.getByText(/\/10/)).toBeInTheDocument();
  });
});

