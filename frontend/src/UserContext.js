// frontend/src/UserContext.js
import { createContext } from 'react';

// Context shape: { 
//   user: { name, role, id, email, ... }, 
//   setUser,
//   notifications: [],
//   unreadCount: 0,
//   addNotification,
//   markAsRead,
//   markAllAsRead
// }
export default createContext({ 
  user: null, 
  setUser: () => {},
  notifications: [],
  unreadCount: 0,
  addNotification: () => {},
  markAsRead: () => {},
  markAllAsRead: () => {}
});
