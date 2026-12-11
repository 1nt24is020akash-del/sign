import React from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import Footer from "./components/Footer";
import Navbar from "./components/Navbar";
import { TranslatorProvider } from "./context/TranslatorContext";
import AboutPage from "./pages/AboutPage";
import HelpPage from "./pages/HelpPage";
import HomePage from "./pages/HomePage";
import HowItWorksPage from "./pages/HowItWorksPage";
import TranslatorPage from "./pages/TranslatorPage";
import VocabularyPage from "./pages/VocabularyPage";

export function AppRoutes() {
  return (
    <div className="app-shell">
      <Navbar />
      <main className="main-content">
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/translator" element={<TranslatorPage />} />
          <Route path="/vocabulary" element={<VocabularyPage />} />
          <Route path="/how-it-works" element={<HowItWorksPage />} />
          <Route path="/help" element={<HelpPage />} />
          <Route path="/about" element={<AboutPage />} />
        </Routes>
      </main>
      <Footer />
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <TranslatorProvider>
        <AppRoutes />
      </TranslatorProvider>
    </BrowserRouter>
  );
}
