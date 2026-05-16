// jest-dom adds custom jest matchers for asserting on DOM nodes.
// allows you to do things like:
// expect(element).toBeInTheDocument()
// learn more: https://github.com/testing-library/jest-dom
import '@testing-library/jest-dom';

const mockCanvasContext = {
  fillStyle: '',
  filter: 'none',
  globalAlpha: 1,
  globalCompositeOperation: 'source-over',
  clearRect: () => {},
  drawImage: () => {},
  fillRect: () => {},
  getImageData: (x = 0, y = 0, width = 1, height = 1) => ({
    data: new Uint8ClampedArray(Math.max(width * height * 4, 4)),
    width,
    height,
  }),
  putImageData: () => {},
};

Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
  configurable: true,
  value: () => mockCanvasContext,
});

Object.defineProperty(HTMLCanvasElement.prototype, 'toDataURL', {
  configurable: true,
  value: () => 'data:image/png;base64,test',
});

jest.mock('axios', () => ({
  create: () => ({
    defaults: { baseURL: 'http://localhost:5000' },
    get: jest.fn(),
    post: jest.fn(),
    interceptors: {
      response: {
        use: jest.fn(),
      },
    },
  }),
}));
