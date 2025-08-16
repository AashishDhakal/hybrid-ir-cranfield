const express = require("express");
const path = require("path");

const app = express();
const port = process.env.PORT || 3000;

app.use((req, res, next) => {
  res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
  res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
  next();
});

app.get("/config.js", (req, res) => {
  res.type("application/javascript");
  const apiUrl = process.env.REACT_APP_API_URL || "http://localhost:8000";
  res.send(`window.API_URL = '${apiUrl}';`);
});

app.use(express.static(path.join(__dirname, "..", "public")));

app.listen(port, () => {
  console.log(`Frontend listening on http://0.0.0.0:${port}`);
});
