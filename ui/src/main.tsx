import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/archivo/standard.css";
import "./styles.css";
import { App } from "./App";

// tema escolhido antes (claro ou escuro); sem escolha, segue o Windows
const saved = localStorage.getItem("tema");
if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
