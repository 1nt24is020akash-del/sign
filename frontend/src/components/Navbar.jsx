import React from "react";
import { NavLink } from "react-router-dom";

const NAV_ITEMS = [
  { to: "/", label: "Home" },
  { to: "/translator", label: "Live Translator" },
  { to: "/vocabulary", label: "Vocabulary" },
  { to: "/how-it-works", label: "How It Works" },
  { to: "/help", label: "Help" },
  { to: "/about", label: "About" }
];

export default function Navbar() {
  return (
    <header className="navbar">
      <div className="navbar-inner">
        <NavLink to="/" className="brand-link" aria-label="ISL Translator Home">
          <span className="brand-mark" aria-hidden="true">ISL</span>
          <span>ISL Translator</span>
        </NavLink>
        <nav className="nav-links" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                `nav-link${isActive ? " active" : ""}`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      </div>
    </header>
  );
}
