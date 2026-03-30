// jest-dom adds custom jest matchers for asserting on DOM nodes.
// allows you to do things like:
// expect(element).toBeInTheDocument()
// learn more: https://github.com/testing-library/jest-dom
import '@testing-library/jest-dom';

// Mock cornerstone libraries for testing
jest.mock('cornerstone-core', () => ({
  enable: jest.fn(),
  disable: jest.fn(),
  loadImage: jest.fn(() => Promise.resolve({ imageId: 'test' })),
  displayImage: jest.fn(),
}));

jest.mock('cornerstone-wado-image-loader', () => ({
  external: {
    cornerstone: null,
    dicomParser: null,
  },
}));

jest.mock('dicom-parser', () => ({}));

// Mock Chart.js for testing
jest.mock('chart.js', () => ({
  Chart: jest.fn(),
  CategoryScale: jest.fn(),
  LinearScale: jest.fn(),
  PointElement: jest.fn(),
  LineElement: jest.fn(),
  Title: jest.fn(),
  Tooltip: jest.fn(),
  Legend: jest.fn(),
  register: jest.fn(),
}));

// Mock react-chartjs-2
jest.mock('react-chartjs-2', () => ({
  Line: () => <div>Chart</div>,
}));
