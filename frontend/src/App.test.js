import { render, screen } from '@testing-library/react';
import App from './App';

jest.mock('react-router-dom', () => ({
  BrowserRouter: ({ children }) => <div>{children}</div>,
  Routes: ({ children }) => {
    const React = require('react');
    const firstRoute = React.Children.toArray(children)[0];
    return <div>{firstRoute?.props?.element}</div>;
  },
  Route: () => null,
  Navigate: ({ to }) => <div data-testid="navigate">{to}</div>,
  Link: ({ children, to, ...props }) => <a href={to} {...props}>{children}</a>,
  useLocation: () => ({ pathname: '/tomato-diagnose' }),
  useNavigate: () => jest.fn(),
  useParams: () => ({}),
}), { virtual: true });

test('renders tomato diagnosis app shell', () => {
  render(<App />);
  expect(screen.getByText(/Tomato Diagnosis/i)).toBeInTheDocument();
});
