const form = document.getElementById("search-form");
const input = document.getElementById("query");
const statusLine = document.getElementById("status");
const grid = document.getElementById("results");

// below this the name guess is shown as a question; those are often wrong
const UNSURE_BELOW = 0.3;

async function runSearch(url, label) {
  statusLine.textContent = "Searching...";
  const started = performance.now();
  let response;
  try {
    response = await fetch(url);
  } catch {
    statusLine.textContent = "Could not reach the server, is app.py running?";
    return;
  }
  if (!response.ok) {
    statusLine.textContent = "Something went wrong (" + response.status + ")";
    return;
  }
  const data = await response.json();
  const ms = Math.round(performance.now() - started);
  statusLine.textContent = `${label} · ${data.results.length} results in ${ms} ms`;
  showResults(data.results);
}

function showResults(results) {
  grid.innerHTML = "";
  for (const r of results) {
    const card = document.createElement("figure");
    card.className = "card";
    card.title = "Click to find images that look like this one";
    card.innerHTML = `
      <img src="${r.image}" loading="lazy" alt="">
      <figcaption>
        <span class="guess"></span>
        <span class="score">score ${r.score.toFixed(2)}</span>
      </figcaption>`;
    // textContent, not innerHTML, for anything that came from the data
    const guess = card.querySelector(".guess");
    const percent = Math.round(r.guess_confidence * 100);
    if (r.guess_confidence < UNSURE_BELOW) {
      guess.textContent = `${r.guess}? (${percent}%)`;
      guess.classList.add("unsure");
    } else {
      guess.textContent = `${r.guess} (${percent}%)`;
    }
    card.addEventListener("click", () => {
      input.value = "";
      history.replaceState(null, "", "/");
      runSearch(`/api/similar/${r.id}`, `Looks like image #${r.id}`);
    });
    grid.appendChild(card);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const q = input.value.trim();
  if (!q) return;
  // keep the query in the address bar so a search can be shared or reloaded
  history.replaceState(null, "", `?q=${encodeURIComponent(q)}`);
  runSearch(`/api/search?q=${encodeURIComponent(q)}`, `"${q}"`);
});

for (const example of document.querySelectorAll("#examples button")) {
  example.addEventListener("click", () => {
    input.value = example.textContent;
    form.requestSubmit();
  });
}

const startQuery = new URLSearchParams(location.search).get("q");
if (startQuery) {
  input.value = startQuery;
  form.requestSubmit();
}
