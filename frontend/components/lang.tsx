"use client";

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { strings, type Lang, type Strings } from "@/lib/i18n";

type Value = { lang: Lang; t: Strings; toggle: () => void };
const LangContext = createContext<Value | null>(null);

export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useState<Lang>("ar");
  useEffect(() => {
    const fromUrl = new URLSearchParams(window.location.search).get("lang");
    if (fromUrl === "ar" || fromUrl === "en") {
      setLang(fromUrl);
      return;
    }
    const stored = window.localStorage.getItem("bayyina-lang");
    if (stored === "ar" || stored === "en") setLang(stored);
  }, []);
  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    window.localStorage.setItem("bayyina-lang", lang);
  }, [lang]);
  return (
    <LangContext.Provider value={{ lang, t: strings[lang], toggle: () => setLang(lang === "ar" ? "en" : "ar") }}>
      {children}
    </LangContext.Provider>
  );
}

export function useLang(): Value {
  const value = useContext(LangContext);
  if (!value) throw new Error("useLang must be used inside LangProvider");
  return value;
}
