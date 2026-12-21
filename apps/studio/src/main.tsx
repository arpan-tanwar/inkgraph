import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/app.css";
import "./styles/telemetry.css";
import "./styles/darkroom.css";
import "./styles/deck.css";
import "./styles/controls.css";
import "./styles/patchbay.css";

import { App } from "./App";

const root = document.getElementById("root");
if (root === null) throw new Error("INKGRAPH studio: #root element is missing from index.html");

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
