(() => {
  "use strict";

  const gameStorageKey = "azul-ai-current-game";
  const apiBase = (window.AZUL_API_BASE || "").replace(/\/+$/, "");
  const elements = {
    form: document.getElementById("new-game-form"),
    seat: document.getElementById("human-seat"),
    starter: document.getElementById("starting-player"),
    bot: document.getElementById("bot-choice"),
    setupError: document.getElementById("setup-error"),
    gameView: document.getElementById("game-view"),
    gameError: document.getElementById("game-error"),
    supplyPanel: document.getElementById("supply-panel"),
(() => {
  "use strict";

  const gameStorageKey = "azul-ai-current-game";
  const apiBase = (window.AZUL_API_BASE || "").replace(/\/+$/, "");
  const elements = {
    form: document.getElementById("new-game-form"),
    seat: document.getElementById("human-seat"),
    starter: document.getElementById("starting-player"),
    bot: document.getElementById("bot-choice"),
    setupError: document.getElementById("setup-error"),
    gameView: document.getElementById("game-view"),
    gameError: document.getElementById("game-error"),
    supplyPanel: document.getElementById("supply-panel"),
    boardsPanel: document.getElementById("boards-panel"),
    round: document.getElementById("round-label"),
    turn: document.getElementById("turn-banner"),
    factoryList: document.getElementById("factory-list"),
    boards: document.getElementById("player-boards"),
    actionCount: document.getElementById("action-count"),
    instructions: document.getElementById("move-instructions"),
    selectedTile: document.getElementById("selected-tile"),
    destinations: document.getElementById("destination-list"),
    gameMessage: document.getElementById("game-message"),
    history: document.getElementById("history-list"),
    newGameShortcut: document.getElementById("new-game-shortcut"),
    recordingStatus: document.getElementById("recording-status"),
    retryConnection: document.getElementById("retry-connection"),
    historyPanel: document.getElementById("history-panel"),
  };

  let metadata = null;
  let gameState = null;
  let selection = null;
  let busy = false;
  let startingGame = false;
  let initializing = false;

  function colorClass(color) {
    return "tile-" + color;
  }

  function colorTitle(color) {
    return color.charAt(0).toUpperCase() + color.slice(1);
  }

  async function requestJson(path, options) {
    const controller = new AbortController();
    const timeoutMs = path === "/api/meta" ? 120000 : 30000;
    const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(`${apiBase}${path}`, {
        ...(options || {}),
        signal: controller.signal,
      });
      let payload;
      try {
        payload = await response.json();
      } catch (error) {
        const parseError = new Error("The game server returned an unreadable response. It may still be waking up; retry in a moment.");
        parseError.status = response.status;
        parseError.transient = response.status >= 500;
        throw parseError;
      }
      if (!response.ok) {
        const requestError = new Error(payload.error || "The request could not be completed.");
        requestError.status = response.status;
        requestError.transient = [502, 503, 504].includes(response.status);
        throw requestError;
      }
      return payload;
    } catch (error) {
      if (error.name === "AbortError") {
        const timeoutError = new Error("The game server took too long to respond. It may still be waking up; retry in a moment.");
        timeoutError.transient = false;
        throw timeoutError;
      }
      if (error instanceof TypeError) {
        const networkError = new Error("Could not reach the game server. It may be waking up or temporarily offline; retry in a moment.");
        networkError.transient = true;
        throw networkError;
      }
      throw error;
    } finally {
      window.clearTimeout(timeout);
    }
  }

  function delay(milliseconds) {
    return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
  }

  function isPhoneLayout() {
    return window.matchMedia("(max-width: 760px)").matches;
  }

  function setConnectionStatus(message, state) {
    const dot = elements.recordingStatus.querySelector("span");
    elements.recordingStatus.replaceChildren(dot, document.createTextNode(message));
    elements.recordingStatus.dataset.state = state || "ready";
    elements.recordingStatus.classList.toggle("recording-disabled", state === "warning" || state === "error");
  }

  function setError(message) {
    const setupMessage = !gameState ? message : "";
    const gameMessage = gameState ? message : "";
    elements.setupError.textContent = setupMessage || "";
    elements.setupError.hidden = !setupMessage;
    if (elements.gameError) {
      elements.gameError.textContent = gameMessage || "";
      elements.gameError.hidden = !gameMessage;
    }
  }

  function legalFor(source, color) {
    if (!gameState) return [];
    return gameState.legal_actions.filter(
      (action) => action.source === source && action.color === color
    );
  }

  function tileButton(source, colorIndex, count) {
    const color = metadata.colors[colorIndex];
    const available = gameState.human_turn && !busy && legalFor(source, colorIndex).length > 0;
    const selected = selection && selection.source === source && selection.color === colorIndex;
    const classNames = ["source-tile", colorClass(color)];
    if (available) classNames.push("available");
    if (selected) classNames.push("selected");
    return `<button type="button" class="${classNames.join(" ")}" data-source="${source}" data-color="${colorIndex}" aria-label="Take ${count} ${colorTitle(color)} from ${source === 5 ? "the center" : "Factory " + (source + 1)}" aria-pressed="${Boolean(selected)}" ${available ? "" : "disabled"}><span>${count}</span></button>`;
  }

  function renderSupply() {
    const sources = gameState.factories.map((counts, index) => ({
      source: index,
      counts,
      label: "Factory " + (index + 1),
      center: false,
    }));
    sources.push({ source: 5, counts: gameState.center, label: "Center", center: true });
    elements.factoryList.innerHTML = sources
      .map((source) => {
        const hasTiles = source.counts.some((count) => count > 0);
        const markerClass = gameState.first_player_marker_in_center ? "" : " absent";
        const marker = source.center
          ? `<span class="center-marker${markerClass}"><span class="marker-token"></span> first player</span>`
          : `<span class="factory-number">${source.source + 1} / 5</span>`;
        const colorTiles = source.counts
          .map((count, color) =>
            count > 0
              ? tileButton(source.source, color, count)
              : `<span class="zero-tile" aria-label="0 ${colorTitle(metadata.colors[color])}">0</span>`
          )
          .join("");
        return `<div class="factory-card${source.center ? " center-card" : ""}${hasTiles ? " has-tiles" : ""}"><div class="factory-top"><span>${source.label}</span>${marker}</div><div class="factory-colors">${colorTiles}</div></div>`;
      })
      .join("");
  }

  function renderWall(player) {
    const cells = [];
    player.wall.forEach((row, rowIndex) => {
      row.forEach((placedColor, columnIndex) => {
        const expectedColor = metadata.colors[(columnIndex - rowIndex + 5) % 5];
        const filled = placedColor !== null;
        const color = filled ? placedColor : expectedColor;
        cells.push(
          `<span class="wall-cell ${colorClass(color)} ${filled ? "filled-wall" : "empty-wall"}" title="Row ${rowIndex + 1}, ${colorTitle(color)}${filled ? " placed" : " space"}" aria-label="${colorTitle(color)} ${filled ? "placed" : "empty space"}"></span>`
        );
      });
    });
    return `<div class="wall-grid" aria-label="Five by five wall">${cells.join("")}</div>`;
  }

  function renderPatternLines(player, interactive) {
    const selectedActions = selection ? legalFor(selection.source, selection.color) : [];
    return player.pattern_lines
      .map((line, rowIndex) => {
        const slots = [];
        for (let slot = 0; slot < line.capacity; slot += 1) {
          if (slot < line.tiles.length) {
            const color = line.tiles[slot];
            slots.push(`<span class="line-slot filled-slot ${colorClass(color)}" title="${colorTitle(color)} tile"></span>`);
          } else {
            slots.push(`<span class="line-slot" aria-hidden="true"></span>`);
          }
        }
        const legal = selectedActions.some((action) => action.destination === rowIndex);
        const enabled = interactive && gameState.human_turn && !busy && Boolean(selection) && legal;
        const rowClasses = ["pattern-row"];
        if (interactive) rowClasses.push("pattern-row-button");
        if (enabled) rowClasses.push("available");
        const countLabel = `${line.tiles.length}/${line.capacity}`;
        const contents = `<span class="line-label">${rowIndex + 1}</span><span class="line-slots">${slots.join("")}</span><span class="line-capacity">${countLabel}</span>`;
        if (!interactive) return `<div class="${rowClasses.join(" ")}" aria-label="Pattern line ${rowIndex + 1}, ${countLabel} spaces filled">${contents}</div>`;
        const description = enabled
          ? `Place selected tiles on pattern line ${rowIndex + 1}, ${countLabel} spaces filled`
          : `Pattern line ${rowIndex + 1}, ${countLabel} spaces filled${selection && !legal ? ", unavailable for this color" : ""}`;
        return `<button type="button" class="${rowClasses.join(" ")}" data-destination="${rowIndex}" aria-label="${description}" title="${description}" ${enabled ? "" : "disabled"}>${contents}</button>`;
      })
      .join("");
  }

  function floorPenalty(count) {
    return metadata.floor_penalties
      .slice(0, Math.min(count, metadata.floor_penalties.length))
      .reduce((sum, value) => sum + value, 0);
  }

  function renderFloor(player) {
    const floorContents = [];
    if (player.marker_on_floor) floorContents.push({ marker: true });
    player.floor_tiles.forEach((color) => floorContents.push({ color }));
    const cells = [];
    for (let index = 0; index < 7; index += 1) {
      const content = floorContents[index];
      if (!content) {
        cells.push(`<span class="floor-space" title="Floor space, penalty ${metadata.floor_penalties[index]}">${metadata.floor_penalties[index]}</span>`);
      } else if (content.marker) {
        cells.push(`<span class="floor-space floor-marker" title="First-player marker">1</span>`);
      } else {
        cells.push(`<span class="floor-space floor-filled ${colorClass(content.color)}" title="${colorTitle(content.color)} tile"></span>`);
      }
    }
    const count = floorContents.length;
    const penalty = floorPenalty(count);
    return `<div class="floor-section"><div class="floor-header"><span>Floor line</span><span class="penalty-total">${count ? penalty + " points" : "clear"}</span></div><div class="floor-spaces">${cells.join("")}</div><div class="floor-legend">Penalties: −1, −1, −2, −2, −2, −3, −3</div></div>`;
  }

  function renderPlayers() {
    const winnerSet = new Set((gameState.result && gameState.result.winners) || []);
    elements.boards.innerHTML = gameState.players
      .map((player) => {
        const active = !gameState.game_over && gameState.current_player === player.index;
        const classes = ["player-card"];
        if (active) classes.push("active-player");
        if (winnerSet.has(player.index)) classes.push("winner-player");
        const role = player.is_human ? "You" : botLabel(gameState.bot_name);
        const starter = gameState.starting_player === player.index ? " · starts" : "";
        const interactive = player.is_human;
        return `<article class="${classes.join(" ")}"><div class="player-card-heading"><div class="player-label">Player ${player.index + 1}<span class="player-role">${role}${starter}</span></div><div class="player-score">${player.score}<small>pts</small></div></div><div class="board-main"><div><p class="board-subtitle">Wall</p>${renderWall(player)}</div><div><p class="board-subtitle">Pattern lines</p><div class="line-list">${renderPatternLines(player, interactive)}</div></div></div>${renderFloor(player)}</article>`;
      })
      .join("");
  }

  function botLabel(value) {
    const labels = {
      heuristic: "Heuristic baseline",
      "heuristic-v2": "Strategic heuristic",
      random: "Random baseline",
      checkpoint: "Trained checkpoint",
    };
    return labels[value] || value.replace(/-/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
  }

  function renderDestinations() {
    const currentPlayer = gameState.players[gameState.human_player];
    const selectedActions = selection ? legalFor(selection.source, selection.color) : [];
    const selectedColor = selection ? metadata.colors[selection.color] : null;
    elements.selectedTile.hidden = !selection;
    if (selection) {
      const sourceName = selection.source === 5 ? "Center" : "Factory " + (selection.source + 1);
      const sourceCounts = selection.source === 5 ? gameState.center : gameState.factories[selection.source];
      const pickedCount = sourceCounts[selection.color];
      elements.selectedTile.innerHTML = `<span class="selected-swatch ${colorClass(selectedColor)}"></span><span><strong>${pickedCount}</strong> ${colorTitle(selectedColor)} from ${sourceName}</span>`;
    }

    const disabled = !gameState.human_turn || busy || !selection;
    const floorLegal = selectedActions.some((action) => action.destination === 5);
    const floorEnabled = !disabled && floorLegal;
    const floorCount = currentPlayer.floor_tiles.length + (currentPlayer.marker_on_floor ? 1 : 0);
    const floorButton = `<button type="button" class="destination-button floor-target ${floorEnabled ? "available" : ""}" data-destination="5" ${floorEnabled ? "" : "disabled"}><strong>Send picked tiles to floor</strong><span>${Math.min(floorCount, 7)}/7 spaces filled</span></button>`;
    elements.destinations.innerHTML = floorButton;
  }

  function renderHistory() {
    const events = (gameState.history || []).slice().reverse();
    if (!events.length) {
      elements.history.innerHTML = '<li class="history-empty">The first move is waiting.</li>';
      return;
    }
    elements.history.innerHTML = events
      .map((event) => {
        const label = event.player === gameState.human_player ? "YOU" : "BOT";
        const item = document.createElement("li");
        item.className = "history-item";
        const badge = document.createElement("span");
        badge.className = "history-player";
        badge.textContent = label;
        const message = document.createElement("span");
        message.textContent = event.message;
        item.appendChild(badge);
        item.appendChild(message);
        return item.outerHTML;
      })
      .join("");
  }

  function renderStatus() {
    elements.round.textContent = gameState.game_over ? "Game complete" : "Round " + gameState.round_number;
    elements.actionCount.textContent = gameState.total_actions + " action" + (gameState.total_actions === 1 ? "" : "s");
    elements.turn.className = "turn-banner";
    elements.gameMessage.hidden = true;
    elements.gameMessage.className = "game-message";

    if (gameState.game_over && gameState.result) {
      const winners = gameState.result.winners;
      const humanWon = winners.includes(gameState.human_player);
      const draw = winners.length === 2;
      elements.turn.textContent = draw ? "Draw" : humanWon ? "You won" : "Bot won";
      elements.turn.classList.add("finished");
      const bonusText = ` End-game bonuses: ${gameState.result.endgame_bonuses[0]}–${gameState.result.endgame_bonuses[1]}.`;
      elements.gameMessage.textContent = draw
        ? `The game is tied after the completed-row tiebreaker. Final score: ${gameState.result.final_scores[0]}–${gameState.result.final_scores[1]}.${bonusText}`
        : `${humanWon ? "Congratulations, you won." : "The bot won this game."} Final score: ${gameState.result.final_scores[0]}–${gameState.result.final_scores[1]}.${bonusText}`;
      if (!draw) elements.gameMessage.classList.add(humanWon ? "won" : "lost");
      elements.gameMessage.hidden = false;
      elements.instructions.textContent = "The final wall, scores and game result are shown above.";
      return;
    }

    if (gameState.truncated) {
      elements.turn.textContent = "Action limit reached";
      elements.turn.classList.add("stopped");
      elements.gameMessage.textContent = `This match stopped at the ${gameState.max_actions}-action safety limit. Start a new game to continue playing.`;
      elements.gameMessage.hidden = false;
      elements.instructions.textContent = "This game reached its action limit.";
      return;
    }

    if (busy || !gameState.human_turn) {
      elements.turn.textContent = "Bot is thinking";
      elements.turn.classList.add("bot-turn");
      elements.instructions.textContent = "The bot is choosing a move…";
      return;
    }
    elements.turn.textContent = "Your turn";
    elements.instructions.textContent = selection
      ? "Tap a green row on your board to place the tiles, or send them to the floor."
      : "Select a color from a factory or the center, then tap a pattern row on your board.";
  }

  function render() {
    if (!gameState || !metadata) return;
    document.body.classList.add("game-active");
    elements.gameView.hidden = false;
    renderStatus();
    renderSupply();
    renderPlayers();
    renderDestinations();
    renderHistory();
  }

  async function startGame(event) {
    event.preventDefault();
    if (!metadata || startingGame) return;
    startingGame = true;
    setError("");
    const submitButton = elements.form.querySelector("button[type='submit']");
    submitButton.disabled = true;
    submitButton.innerHTML = '<span>Starting…</span>';
    selection = null;
    try {
      const payload = await requestJson("/api/games", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          human_player: Number(elements.seat.value),
          starting_player: Number(elements.starter.value),
          bot: elements.bot.value,
        }),
      });
      gameState = payload;
      localStorage.setItem(gameStorageKey, payload.game_id);
      render();
      elements.gameView.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
      setError(error.message);
    } finally {
      startingGame = false;
      submitButton.disabled = !metadata;
      submitButton.innerHTML = '<span>Start game</span><span aria-hidden="true">↗</span>';
    }
  }

  async function playAction(destination) {
    if (!selection || !gameState || busy) return;
    const action = legalFor(selection.source, selection.color).find(
      (candidate) => candidate.destination === destination
    );
    if (!action) return;
    const previousState = gameState;
    let moveCompleted = false;
    busy = true;
    setError("");
    render();
    try {
      const postAction = () => requestJson(`/api/games/${previousState.game_id}/actions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(action),
      });
      try {
        gameState = await postAction();
      } catch (error) {
        if (!error.transient && error.status !== 404) throw error;
        const refreshedState = await requestJson(`/api/games/${previousState.game_id}`);
        if (refreshedState.total_actions > previousState.total_actions) {
          gameState = refreshedState;
        } else if (refreshedState.total_actions === previousState.total_actions) {
          gameState = await postAction();
        } else {
          throw new Error("The saved match is older than this page. Reload the page to continue from its latest saved state.");
        }
      }
      selection = null;
      localStorage.setItem(gameStorageKey, gameState.game_id);
      moveCompleted = true;
    } catch (error) {
      setError(error.message);
    } finally {
      busy = false;
      render();
      if (moveCompleted && isPhoneLayout()) {
        elements.supplyPanel.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }
  }

  async function restoreGame() {
    const gameId = localStorage.getItem(gameStorageKey);
    if (!gameId) return;
    try {
      gameState = await requestJson(`/api/games/${gameId}`);
      render();
    } catch (error) {
      if (error.status === 404) {
        localStorage.removeItem(gameStorageKey);
        setError("Your saved match could not be found. Start a new game to continue.");
      } else {
        throw new Error(`Could not reconnect to your saved game. ${error.message}`);
      }
    }
  }

  elements.form.addEventListener("submit", startGame);
  elements.factoryList.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-source]");
    if (!button || !gameState || busy) return;
    const next = { source: Number(button.dataset.source), color: Number(button.dataset.color) };
    if (selection && selection.source === next.source && selection.color === next.color) {
      selection = null;
    } else {
      selection = next;
    }
    render();
    if (selection && isPhoneLayout()) {
      elements.boardsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  });
  elements.boards.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-destination]");
    if (button && !button.disabled) playAction(Number(button.dataset.destination));
  });
  elements.destinations.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-destination]");
    if (button && !button.disabled) playAction(Number(button.dataset.destination));
  });
  elements.newGameShortcut.addEventListener("click", () => {
    elements.form.requestSubmit();
  });

  async function loadMetadata() {
    let lastError;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      try {
        return await requestJson("/api/meta");
      } catch (error) {
        lastError = error;
        if (!error.transient || attempt === 2) break;
        setConnectionStatus(`Waking game server… retry ${attempt + 1}/2`, "connecting");
        await delay(attempt === 0 ? 1500 : 3500);
      }
    }
    throw lastError;
  }

  async function initialize() {
    if (initializing) return;
    initializing = true;
    elements.retryConnection.hidden = true;
    elements.form.querySelector("button[type='submit']").disabled = true;
    elements.bot.disabled = true;
    setError("");
    setConnectionStatus("Connecting…", "connecting");
    const wakingTimer = window.setTimeout(() => {
      if (elements.recordingStatus.textContent === "Connecting…") {
        setConnectionStatus("Waking game server…", "connecting");
      }
    }, 5000);
    let metadataLoaded = false;
    try {
      metadata = await loadMetadata();
      metadataLoaded = true;
      setConnectionStatus(
        metadata.recording_enabled ? "Games saved privately" : "Game recording not configured",
        metadata.recording_enabled ? "ready" : "warning"
      );
      elements.bot.innerHTML = metadata.bots
        .map((bot) => {
          const label = botLabel(bot);
          return `<option value="${bot}">${label}</option>`;
        })
        .join("");
      elements.bot.value = metadata.default_bot;
      elements.bot.disabled = false;
      await restoreGame();
    } catch (error) {
      setError(error.message);
      setConnectionStatus("Connection needs attention", "error");
      elements.retryConnection.hidden = false;
    } finally {
      if (metadataLoaded) elements.form.querySelector("button[type='submit']").disabled = false;
      window.clearTimeout(wakingTimer);
      initializing = false;
    }
  }

  elements.retryConnection.addEventListener("click", initialize);

  if (elements.historyPanel) {
    elements.historyPanel.open = !isPhoneLayout();
  }

  initialize();
})();
    boardsPanel: document.getElementById("boards-panel"),
    round: document.getElementById("round-label"),
    turn: document.getElementById("turn-banner"),
    factoryList: document.getElementById("factory-list"),
    boards: document.getElementById("player-boards"),
    actionCount: document.getElementById("action-count"),
    instructions: document.getElementById("move-instructions"),
    selectedTile: document.getElementById("selected-tile"),
    destinations: document.getElementById("destination-list"),
    gameMessage: document.getElementById("game-message"),
    history: document.getElementById("history-list"),
    newGameShortcut: document.getElementById("new-game-shortcut"),
    recordingStatus: document.getElementById("recording-status"),
    retryConnection: document.getElementById("retry-connection"),
    historyPanel: document.getElementById("history-panel"),
  };

  let metadata = null;
  let gameState = null;
  let selection = null;
  let busy = false;
  let startingGame = false;
  let initializing = false;

  function colorClass(color) {
    return "tile-" + color;
  }

  function colorTitle(color) {
    return color.charAt(0).toUpperCase() + color.slice(1);
  }

  async function requestJson(path, options) {
    const controller = new AbortController();
    const timeoutMs = path === "/api/meta" ? 120000 : 30000;
    const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(`${apiBase}${path}`, {
        ...(options || {}),
        signal: controller.signal,
      });
      let payload;
      try {
        payload = await response.json();
      } catch (error) {
        const parseError = new Error("The game server returned an unreadable response. It may still be waking up; retry in a moment.");
        parseError.status = response.status;
        parseError.transient = response.status >= 500;
        throw parseError;
      }
      if (!response.ok) {
        const requestError = new Error(payload.error || "The request could not be completed.");
        requestError.status = response.status;
        requestError.transient = [502, 503, 504].includes(response.status);
        throw requestError;
      }
      return payload;
    } catch (error) {
      if (error.name === "AbortError") {
        const timeoutError = new Error("The game server took too long to respond. It may still be waking up; retry in a moment.");
        timeoutError.transient = false;
        throw timeoutError;
      }
      if (error instanceof TypeError) {
        const networkError = new Error("Could not reach the game server. It may be waking up or temporarily offline; retry in a moment.");
        networkError.transient = true;
        throw networkError;
      }
      throw error;
    } finally {
      window.clearTimeout(timeout);
    }
  }

  function delay(milliseconds) {
    return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
  }

  function isPhoneLayout() {
    return window.matchMedia("(max-width: 760px)").matches;
  }

  function setConnectionStatus(message, state) {
    const dot = elements.recordingStatus.querySelector("span");
    elements.recordingStatus.replaceChildren(dot, document.createTextNode(message));
    elements.recordingStatus.dataset.state = state || "ready";
    elements.recordingStatus.classList.toggle("recording-disabled", state === "warning" || state === "error");
  }

  function setError(message) {
    const setupMessage = !gameState ? message : "";
    const gameMessage = gameState ? message : "";
    elements.setupError.textContent = setupMessage || "";
    elements.setupError.hidden = !setupMessage;
    if (elements.gameError) {
      elements.gameError.textContent = gameMessage || "";
      elements.gameError.hidden = !gameMessage;
    }
  }

  function legalFor(source, color) {
    if (!gameState) return [];
    return gameState.legal_actions.filter(
      (action) => action.source === source && action.color === color
    );
  }

  function tileButton(source, colorIndex, count) {
    const color = metadata.colors[colorIndex];
    const available = gameState.human_turn && !busy && legalFor(source, colorIndex).length > 0;
    const selected = selection && selection.source === source && selection.color === colorIndex;
    const classNames = ["source-tile", colorClass(color)];
    if (available) classNames.push("available");
    if (selected) classNames.push("selected");
    return `<button type="button" class="${classNames.join(" ")}" data-source="${source}" data-color="${colorIndex}" aria-label="Take ${count} ${colorTitle(color)} from ${source === 5 ? "the center" : "Factory " + (source + 1)}" aria-pressed="${Boolean(selected)}" ${available ? "" : "disabled"}><span>${count}</span></button>`;
  }

  function renderSupply() {
    const sources = gameState.factories.map((counts, index) => ({
      source: index,
      counts,
      label: "Factory " + (index + 1),
      center: false,
    }));
    sources.push({ source: 5, counts: gameState.center, label: "Center", center: true });
    elements.factoryList.innerHTML = sources
      .map((source) => {
        const hasTiles = source.counts.some((count) => count > 0);
        const markerClass = gameState.first_player_marker_in_center ? "" : " absent";
        const marker = source.center
          ? `<span class="center-marker${markerClass}"><span class="marker-token"></span> first player</span>`
          : `<span class="factory-number">${source.source + 1} / 5</span>`;
        const colorTiles = source.counts
          .map((count, color) =>
            count > 0
              ? tileButton(source.source, color, count)
              : `<span class="zero-tile" aria-label="0 ${colorTitle(metadata.colors[color])}">0</span>`
          )
          .join("");
        return `<div class="factory-card${source.center ? " center-card" : ""}${hasTiles ? " has-tiles" : ""}"><div class="factory-top"><span>${source.label}</span>${marker}</div><div class="factory-colors">${colorTiles}</div></div>`;
      })
      .join("");
  }

  function renderWall(player) {
    const cells = [];
    player.wall.forEach((row, rowIndex) => {
      row.forEach((placedColor, columnIndex) => {
        const expectedColor = metadata.colors[(columnIndex - rowIndex + 5) % 5];
        const filled = placedColor !== null;
        const color = filled ? placedColor : expectedColor;
        cells.push(
          `<span class="wall-cell ${colorClass(color)} ${filled ? "filled-wall" : "empty-wall"}" title="Row ${rowIndex + 1}, ${colorTitle(color)}${filled ? " placed" : " space"}" aria-label="${colorTitle(color)} ${filled ? "placed" : "empty space"}"></span>`
        );
      });
    });
    return `<div class="wall-grid" aria-label="Five by five wall">${cells.join("")}</div>`;
  }

  function renderPatternLines(player, interactive) {
    const selectedActions = selection ? legalFor(selection.source, selection.color) : [];
    return player.pattern_lines
      .map((line, rowIndex) => {
        const slots = [];
        for (let slot = 0; slot < line.capacity; slot += 1) {
          if (slot < line.tiles.length) {
            const color = line.tiles[slot];
            slots.push(`<span class="line-slot filled-slot ${colorClass(color)}" title="${colorTitle(color)} tile"></span>`);
          } else {
            slots.push(`<span class="line-slot" aria-hidden="true"></span>`);
          }
        }
        const legal = selectedActions.some((action) => action.destination === rowIndex);
        const enabled = interactive && gameState.human_turn && !busy && Boolean(selection) && legal;
        const rowClasses = ["pattern-row"];
        if (interactive) rowClasses.push("pattern-row-button");
        if (enabled) rowClasses.push("available");
        const countLabel = `${line.tiles.length}/${line.capacity}`;
        const contents = `<span class="line-label">${rowIndex + 1}</span><span class="line-slots">${slots.join("")}</span><span class="line-capacity">${countLabel}</span>`;
        if (!interactive) return `<div class="${rowClasses.join(" ")}" aria-label="Pattern line ${rowIndex + 1}, ${countLabel} spaces filled">${contents}</div>`;
        const description = enabled
          ? `Place selected tiles on pattern line ${rowIndex + 1}, ${countLabel} spaces filled`
          : `Pattern line ${rowIndex + 1}, ${countLabel} spaces filled${selection && !legal ? ", unavailable for this color" : ""}`;
        return `<button type="button" class="${rowClasses.join(" ")}" data-destination="${rowIndex}" aria-label="${description}" title="${description}" ${enabled ? "" : "disabled"}>${contents}</button>`;
      })
      .join("");
  }

  function floorPenalty(count) {
    return metadata.floor_penalties
      .slice(0, Math.min(count, metadata.floor_penalties.length))
      .reduce((sum, value) => sum + value, 0);
  }

  function renderFloor(player) {
    const floorContents = [];
    if (player.marker_on_floor) floorContents.push({ marker: true });
    player.floor_tiles.forEach((color) => floorContents.push({ color }));
    const cells = [];
    for (let index = 0; index < 7; index += 1) {
      const content = floorContents[index];
      if (!content) {
        cells.push(`<span class="floor-space" title="Floor space, penalty ${metadata.floor_penalties[index]}">${metadata.floor_penalties[index]}</span>`);
      } else if (content.marker) {
        cells.push(`<span class="floor-space floor-marker" title="First-player marker">1</span>`);
      } else {
        cells.push(`<span class="floor-space floor-filled ${colorClass(content.color)}" title="${colorTitle(content.color)} tile"></span>`);
      }
    }
    const count = floorContents.length;
    const penalty = floorPenalty(count);
    return `<div class="floor-section"><div class="floor-header"><span>Floor line</span><span class="penalty-total">${count ? penalty + " points" : "clear"}</span></div><div class="floor-spaces">${cells.join("")}</div><div class="floor-legend">Penalties: −1, −1, −2, −2, −2, −3, −3</div></div>`;
  }

  function renderPlayers() {
    const winnerSet = new Set((gameState.result && gameState.result.winners) || []);
    elements.boards.innerHTML = gameState.players
      .map((player) => {
        const active = !gameState.game_over && gameState.current_player === player.index;
        const classes = ["player-card"];
        if (active) classes.push("active-player");
        if (winnerSet.has(player.index)) classes.push("winner-player");
        const role = player.is_human ? "You" : botLabel(gameState.bot_name);
        const starter = gameState.starting_player === player.index ? " · starts" : "";
        const interactive = player.is_human;
        return `<article class="${classes.join(" ")}"><div class="player-card-heading"><div class="player-label">Player ${player.index + 1}<span class="player-role">${role}${starter}</span></div><div class="player-score">${player.score}<small>pts</small></div></div><div class="board-main"><div><p class="board-subtitle">Wall</p>${renderWall(player)}</div><div><p class="board-subtitle">Pattern lines</p><div class="line-list">${renderPatternLines(player, interactive)}</div></div></div>${renderFloor(player)}</article>`;
      })
      .join("");
  }

  function botLabel(value) {
    const labels = {
      heuristic: "Heuristic baseline",
      "heuristic-v2": "Strategic heuristic",
      random: "Random baseline",
      checkpoint: "Trained checkpoint",
    };
    return labels[value] || value.replace(/-/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
  }

  function renderDestinations() {
    const currentPlayer = gameState.players[gameState.human_player];
    const selectedActions = selection ? legalFor(selection.source, selection.color) : [];
    const selectedColor = selection ? metadata.colors[selection.color] : null;
    elements.selectedTile.hidden = !selection;
    if (selection) {
      const sourceName = selection.source === 5 ? "Center" : "Factory " + (selection.source + 1);
      const sourceCounts = selection.source === 5 ? gameState.center : gameState.factories[selection.source];
      const pickedCount = sourceCounts[selection.color];
      elements.selectedTile.innerHTML = `<span class="selected-swatch ${colorClass(selectedColor)}"></span><span><strong>${pickedCount}</strong> ${colorTitle(selectedColor)} from ${sourceName}</span>`;
    }

    const disabled = !gameState.human_turn || busy || !selection;
    const floorLegal = selectedActions.some((action) => action.destination === 5);
    const floorEnabled = !disabled && floorLegal;
    const floorCount = currentPlayer.floor_tiles.length + (currentPlayer.marker_on_floor ? 1 : 0);
    const floorButton = `<button type="button" class="destination-button floor-target ${floorEnabled ? "available" : ""}" data-destination="5" ${floorEnabled ? "" : "disabled"}><strong>Send picked tiles to floor</strong><span>${Math.min(floorCount, 7)}/7 spaces filled</span></button>`;
    elements.destinations.innerHTML = floorButton;
  }

  function renderHistory() {
    const events = (gameState.history || []).slice().reverse();
    if (!events.length) {
      elements.history.innerHTML = '<li class="history-empty">The first move is waiting.</li>';
      return;
    }
    elements.history.innerHTML = events
      .map((event) => {
        const label = event.player === gameState.human_player ? "YOU" : "BOT";
        const item = document.createElement("li");
        item.className = "history-item";
        const badge = document.createElement("span");
        badge.className = "history-player";
        badge.textContent = label;
        const message = document.createElement("span");
        message.textContent = event.message;
        item.appendChild(badge);
        item.appendChild(message);
        return item.outerHTML;
      })
      .join("");
  }

  function renderStatus() {
    elements.round.textContent = gameState.game_over ? "Game complete" : "Round " + gameState.round_number;
    elements.actionCount.textContent = gameState.total_actions + " action" + (gameState.total_actions === 1 ? "" : "s");
    elements.turn.className = "turn-banner";
    elements.gameMessage.hidden = true;
    elements.gameMessage.className = "game-message";

    if (gameState.game_over && gameState.result) {
      const winners = gameState.result.winners;
      const humanWon = winners.includes(gameState.human_player);
      const draw = winners.length === 2;
      elements.turn.textContent = draw ? "Draw" : humanWon ? "You won" : "Bot won";
      elements.turn.classList.add("finished");
      const bonusText = ` End-game bonuses: ${gameState.result.endgame_bonuses[0]}–${gameState.result.endgame_bonuses[1]}.`;
      elements.gameMessage.textContent = draw
        ? `The game is tied after the completed-row tiebreaker. Final score: ${gameState.result.final_scores[0]}–${gameState.result.final_scores[1]}.${bonusText}`
        : `${humanWon ? "Congratulations, you won." : "The bot won this game."} Final score: ${gameState.result.final_scores[0]}–${gameState.result.final_scores[1]}.${bonusText}`;
      if (!draw) elements.gameMessage.classList.add(humanWon ? "won" : "lost");
      elements.gameMessage.hidden = false;
      elements.instructions.textContent = "The final wall, scores and game result are shown above.";
      return;
    }

    if (gameState.truncated) {
      elements.turn.textContent = "Action limit reached";
      elements.turn.classList.add("stopped");
      elements.gameMessage.textContent = `This match stopped at the ${gameState.max_actions}-action safety limit. Start a new game to continue playing.`;
      elements.gameMessage.hidden = false;
      elements.instructions.textContent = "This game reached its action limit.";
      return;
    }

    if (busy || !gameState.human_turn) {
      elements.turn.textContent = "Bot is thinking";
      elements.turn.classList.add("bot-turn");
      elements.instructions.textContent = "The bot is choosing a move…";
      return;
    }
    elements.turn.textContent = "Your turn";
    elements.instructions.textContent = selection
      ? "Tap a green row on your board to place the tiles, or send them to the floor."
      : "Select a color from a factory or the center, then tap a pattern row on your board.";
  }

  function render() {
    if (!gameState || !metadata) return;
    document.body.classList.add("game-active");
    elements.gameView.hidden = false;
    renderStatus();
    renderSupply();
    renderPlayers();
    renderDestinations();
    renderHistory();
  }

  async function startGame(event) {
    event.preventDefault();
    if (!metadata || startingGame) return;
    startingGame = true;
    setError("");
    const submitButton = elements.form.querySelector("button[type='submit']");
    submitButton.disabled = true;
    submitButton.innerHTML = '<span>Starting…</span>';
    selection = null;
    try {
      const payload = await requestJson("/api/games", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          human_player: Number(elements.seat.value),
          starting_player: Number(elements.starter.value),
          bot: elements.bot.value,
        }),
      });
      gameState = payload;
      localStorage.setItem(gameStorageKey, payload.game_id);
      render();
      elements.gameView.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
      setError(error.message);
    } finally {
      startingGame = false;
      submitButton.disabled = !metadata;
      submitButton.innerHTML = '<span>Start game</span><span aria-hidden="true">↗</span>';
    }
  }

  async function playAction(destination) {
    if (!selection || !gameState || busy) return;
    const action = legalFor(selection.source, selection.color).find(
      (candidate) => candidate.destination === destination
    );
    if (!action) return;
    const previousState = gameState;
    let moveCompleted = false;
    busy = true;
    setError("");
    render();
    try {
      const postAction = () => requestJson(`/api/games/${previousState.game_id}/actions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(action),
      });
      try {
        gameState = await postAction();
      } catch (error) {
        if (!error.transient && error.status !== 404) throw error;
        const refreshedState = await requestJson(`/api/games/${previousState.game_id}`);
        if (refreshedState.total_actions > previousState.total_actions) {
          gameState = refreshedState;
        } else if (refreshedState.total_actions === previousState.total_actions) {
          gameState = await postAction();
        } else {
          throw new Error("The saved match is older than this page. Reload the page to continue from its latest saved state.");
        }
      }
      selection = null;
      localStorage.setItem(gameStorageKey, gameState.game_id);
      moveCompleted = true;
    } catch (error) {
      setError(error.message);
    } finally {
      busy = false;
      render();
      if (moveCompleted && isPhoneLayout()) {
        elements.supplyPanel.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }
  }

  async function restoreGame() {
    const gameId = localStorage.getItem(gameStorageKey);
    if (!gameId) return;
    try {
      gameState = await requestJson(`/api/games/${gameId}`);
      render();
    } catch (error) {
      if (error.status === 404) {
        localStorage.removeItem(gameStorageKey);
        setError("Your saved match could not be found. Start a new game to continue.");
      } else {
        throw new Error(`Could not reconnect to your saved game. ${error.message}`);
      }
    }
  }

  elements.form.addEventListener("submit", startGame);
  elements.factoryList.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-source]");
    if (!button || !gameState || busy) return;
    const next = { source: Number(button.dataset.source), color: Number(button.dataset.color) };
    if (selection && selection.source === next.source && selection.color === next.color) {
      selection = null;
    } else {
      selection = next;
    }
    render();
    if (selection && isPhoneLayout()) {
      elements.boardsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  });
  elements.boards.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-destination]");
    if (button && !button.disabled) playAction(Number(button.dataset.destination));
  });
  elements.destinations.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-destination]");
    if (button && !button.disabled) playAction(Number(button.dataset.destination));
  });
  elements.newGameShortcut.addEventListener("click", () => {
    elements.form.requestSubmit();
  });

  async function loadMetadata() {
    let lastError;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      try {
        return await requestJson("/api/meta");
      } catch (error) {
        lastError = error;
        if (!error.transient || attempt === 2) break;
        setConnectionStatus(`Waking game server… retry ${attempt + 1}/2`, "connecting");
        await delay(attempt === 0 ? 1500 : 3500);
      }
    }
    throw lastError;
  }

  async function initialize() {
    if (initializing) return;
    initializing = true;
    elements.retryConnection.hidden = true;
    elements.form.querySelector("button[type='submit']").disabled = true;
    elements.bot.disabled = true;
    setError("");
    setConnectionStatus("Connecting…", "connecting");
    const wakingTimer = window.setTimeout(() => {
      if (elements.recordingStatus.textContent === "Connecting…") {
        setConnectionStatus("Waking game server…", "connecting");
      }
    }, 5000);
    let metadataLoaded = false;
    try {
      metadata = await loadMetadata();
      metadataLoaded = true;
      setConnectionStatus(
        metadata.recording_enabled ? "Games saved privately" : "Game recording not configured",
        metadata.recording_enabled ? "ready" : "warning"
      );
      elements.bot.innerHTML = metadata.bots
        .map((bot) => {
          const label = botLabel(bot);
          return `<option value="${bot}">${label}</option>`;
        })
        .join("");
      elements.bot.value = metadata.default_bot;
      elements.bot.disabled = false;
      await restoreGame();
    } catch (error) {
      setError(error.message);
      setConnectionStatus("Connection needs attention", "error");
      elements.retryConnection.hidden = false;
    } finally {
      if (metadataLoaded) elements.form.querySelector("button[type='submit']").disabled = false;
      window.clearTimeout(wakingTimer);
      initializing = false;
    }
  }

  elements.retryConnection.addEventListener("click", initialize);

  if (elements.historyPanel) {
    elements.historyPanel.open = !isPhoneLayout();
  }

  initialize();
})();
(() => {
  "use strict";

  const gameStorageKey = "azul-ai-current-game";
  const apiBase = (window.AZUL_API_BASE || "").replace(/\/+$/, "");
  const elements = {
    form: document.getElementById("new-game-form"),
    seat: document.getElementById("human-seat"),
    starter: document.getElementById("starting-player"),
    bot: document.getElementById("bot-choice"),
    setupError: document.getElementById("setup-error"),
    gameView: document.getElementById("game-view"),
    gameError: document.getElementById("game-error"),
    supplyPanel: document.getElementById("supply-panel"),
    boardsPanel: document.getElementById("boards-panel"),
    round: document.getElementById("round-label"),
    turn: document.getElementById("turn-banner"),
    factoryList: document.getElementById("factory-list"),
    boards: document.getElementById("player-boards"),
    actionCount: document.getElementById("action-count"),
    instructions: document.getElementById("move-instructions"),
    selectedTile: document.getElementById("selected-tile"),
    destinations: document.getElementById("destination-list"),
    gameMessage: document.getElementById("game-message"),
    history: document.getElementById("history-list"),
    newGameShortcut: document.getElementById("new-game-shortcut"),
    recordingStatus: document.getElementById("recording-status"),
    retryConnection: document.getElementById("retry-connection"),
    historyPanel: document.getElementById("history-panel"),
  };

  let metadata = null;
  let gameState = null;
  let selection = null;
  let busy = false;
  let startingGame = false;
  let initializing = false;

  function colorClass(color) {
    return "tile-" + color;
  }

  function colorTitle(color) {
    return color.charAt(0).toUpperCase() + color.slice(1);
  }

  async function requestJson(path, options) {
    const controller = new AbortController();
    const timeoutMs = path === "/api/meta" ? 120000 : 30000;
    const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(`${apiBase}${path}`, {
        ...(options || {}),
        signal: controller.signal,
      });
      let payload;
      try {
        payload = await response.json();
      } catch (error) {
        const parseError = new Error("The game server returned an unreadable response. It may still be waking up; retry in a moment.");
        parseError.status = response.status;
        parseError.transient = response.status >= 500;
        throw parseError;
      }
      if (!response.ok) {
        const requestError = new Error(payload.error || "The request could not be completed.");
        requestError.status = response.status;
        requestError.transient = [502, 503, 504].includes(response.status);
        throw requestError;
      }
      return payload;
    } catch (error) {
      if (error.name === "AbortError") {
        const timeoutError = new Error("The game server took too long to respond. It may still be waking up; retry in a moment.");
        timeoutError.transient = false;
        throw timeoutError;
      }
      if (error instanceof TypeError) {
        const networkError = new Error("Could not reach the game server. It may be waking up or temporarily offline; retry in a moment.");
        networkError.transient = true;
        throw networkError;
      }
      throw error;
    } finally {
      window.clearTimeout(timeout);
    }
  }

  function delay(milliseconds) {
    return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
  }

  function isPhoneLayout() {
    return window.matchMedia("(max-width: 760px)").matches;
  }

  function setConnectionStatus(message, state) {
    const dot = elements.recordingStatus.querySelector("span");
    elements.recordingStatus.replaceChildren(dot, document.createTextNode(message));
    elements.recordingStatus.dataset.state = state || "ready";
    elements.recordingStatus.classList.toggle("recording-disabled", state === "warning" || state === "error");
  }

  function setError(message) {
    const setupMessage = !gameState ? message : "";
    const gameMessage = gameState ? message : "";
    elements.setupError.textContent = setupMessage || "";
    elements.setupError.hidden = !setupMessage;
    if (elements.gameError) {
      elements.gameError.textContent = gameMessage || "";
      elements.gameError.hidden = !gameMessage;
    }
  }

  function legalFor(source, color) {
    if (!gameState) return [];
    return gameState.legal_actions.filter(
      (action) => action.source === source && action.color === color
    );
  }

  function tileButton(source, colorIndex, count) {
    const color = metadata.colors[colorIndex];
    const available = gameState.human_turn && !busy && legalFor(source, colorIndex).length > 0;
    const selected = selection && selection.source === source && selection.color === colorIndex;
    const classNames = ["source-tile", colorClass(color)];
    if (available) classNames.push("available");
    if (selected) classNames.push("selected");
    return `<button type="button" class="${classNames.join(" ")}" data-source="${source}" data-color="${colorIndex}" aria-label="Take ${count} ${colorTitle(color)} from ${source === 5 ? "the center" : "Factory " + (source + 1)}" aria-pressed="${Boolean(selected)}" ${available ? "" : "disabled"}><span>${count}</span></button>`;
  }

  function renderSupply() {
    const sources = gameState.factories.map((counts, index) => ({
      source: index,
      counts,
      label: "Factory " + (index + 1),
      center: false,
    }));
    sources.push({ source: 5, counts: gameState.center, label: "Center", center: true });
    elements.factoryList.innerHTML = sources
      .map((source) => {
        const hasTiles = source.counts.some((count) => count > 0);
        const markerClass = gameState.first_player_marker_in_center ? "" : " absent";
        const marker = source.center
          ? `<span class="center-marker${markerClass}"><span class="marker-token"></span> first player</span>`
          : `<span class="factory-number">${source.source + 1} / 5</span>`;
        const colorTiles = source.counts
          .map((count, color) =>
            count > 0
              ? tileButton(source.source, color, count)
              : `<span class="zero-tile" aria-label="0 ${colorTitle(metadata.colors[color])}">0</span>`
          )
          .join("");
        return `<div class="factory-card${source.center ? " center-card" : ""}${hasTiles ? " has-tiles" : ""}"><div class="factory-top"><span>${source.label}</span>${marker}</div><div class="factory-colors">${colorTiles}</div></div>`;
      })
      .join("");
  }

  function renderWall(player) {
    const cells = [];
    player.wall.forEach((row, rowIndex) => {
      row.forEach((placedColor, columnIndex) => {
        const expectedColor = metadata.colors[(columnIndex - rowIndex + 5) % 5];
        const filled = placedColor !== null;
        const color = filled ? placedColor : expectedColor;
        cells.push(
          `<span class="wall-cell ${colorClass(color)} ${filled ? "filled-wall" : "empty-wall"}" title="Row ${rowIndex + 1}, ${colorTitle(color)}${filled ? " placed" : " space"}" aria-label="${colorTitle(color)} ${filled ? "placed" : "empty space"}"></span>`
        );
      });
    });
    return `<div class="wall-grid" aria-label="Five by five wall">${cells.join("")}</div>`;
  }

  function renderPatternLines(player, interactive) {
    const selectedActions = selection ? legalFor(selection.source, selection.color) : [];
    return player.pattern_lines
      .map((line, rowIndex) => {
        const slots = [];
        for (let slot = 0; slot < line.capacity; slot += 1) {
          if (slot < line.tiles.length) {
            const color = line.tiles[slot];
            slots.push(`<span class="line-slot filled-slot ${colorClass(color)}" title="${colorTitle(color)} tile"></span>`);
          } else {
            slots.push(`<span class="line-slot" aria-hidden="true"></span>`);
          }
        }
        const legal = selectedActions.some((action) => action.destination === rowIndex);
        const enabled = interactive && gameState.human_turn && !busy && Boolean(selection) && legal;
        const rowClasses = ["pattern-row"];
        if (interactive) rowClasses.push("pattern-row-button");
        if (enabled) rowClasses.push("available");
        const countLabel = `${line.tiles.length}/${line.capacity}`;
        const contents = `<span class="line-label">${rowIndex + 1}</span><span class="line-slots">${slots.join("")}</span><span class="line-capacity">${countLabel}</span>`;
        if (!interactive) return `<div class="${rowClasses.join(" ")}" aria-label="Pattern line ${rowIndex + 1}, ${countLabel} spaces filled">${contents}</div>`;
        const description = enabled
          ? `Place selected tiles on pattern line ${rowIndex + 1}, ${countLabel} spaces filled`
          : `Pattern line ${rowIndex + 1}, ${countLabel} spaces filled${selection && !legal ? ", unavailable for this color" : ""}`;
        return `<button type="button" class="${rowClasses.join(" ")}" data-destination="${rowIndex}" aria-label="${description}" title="${description}" ${enabled ? "" : "disabled"}>${contents}</button>`;
      })
      .join("");
  }

  function floorPenalty(count) {
    return metadata.floor_penalties
      .slice(0, Math.min(count, metadata.floor_penalties.length))
      .reduce((sum, value) => sum + value, 0);
  }

  function renderFloor(player) {
    const floorContents = [];
    if (player.marker_on_floor) floorContents.push({ marker: true });
    player.floor_tiles.forEach((color) => floorContents.push({ color }));
    const cells = [];
    for (let index = 0; index < 7; index += 1) {
      const content = floorContents[index];
      if (!content) {
        cells.push(`<span class="floor-space" title="Floor space, penalty ${metadata.floor_penalties[index]}">${metadata.floor_penalties[index]}</span>`);
      } else if (content.marker) {
        cells.push(`<span class="floor-space floor-marker" title="First-player marker">1</span>`);
      } else {
        cells.push(`<span class="floor-space floor-filled ${colorClass(content.color)}" title="${colorTitle(content.color)} tile"></span>`);
      }
    }
    const count = floorContents.length;
    const penalty = floorPenalty(count);
    return `<div class="floor-section"><div class="floor-header"><span>Floor line</span><span class="penalty-total">${count ? penalty + " points" : "clear"}</span></div><div class="floor-spaces">${cells.join("")}</div><div class="floor-legend">Penalties: −1, −1, −2, −2, −2, −3, −3</div></div>`;
  }

  function renderPlayers() {
    const winnerSet = new Set((gameState.result && gameState.result.winners) || []);
    elements.boards.innerHTML = gameState.players
      .map((player) => {
        const active = !gameState.game_over && gameState.current_player === player.index;
        const classes = ["player-card"];
        if (active) classes.push("active-player");
        if (winnerSet.has(player.index)) classes.push("winner-player");
        const role = player.is_human ? "You" : titleCase(gameState.bot_name);
        const starter = gameState.starting_player === player.index ? " · starts" : "";
        const interactive = player.is_human;
        return `<article class="${classes.join(" ")}"><div class="player-card-heading"><div class="player-label">Player ${player.index + 1}<span class="player-role">${role}${starter}</span></div><div class="player-score">${player.score}<small>pts</small></div></div><div class="board-main"><div><p class="board-subtitle">Wall</p>${renderWall(player)}</div><div><p class="board-subtitle">Pattern lines</p><div class="line-list">${renderPatternLines(player, interactive)}</div></div></div>${renderFloor(player)}</article>`;
      })
      .join("");
  }

  function titleCase(value) {
    if (value === "checkpoint") return "Trained bot";
    return value.charAt(0).toUpperCase() + value.slice(1) + " bot";
  }

  function renderDestinations() {
    const currentPlayer = gameState.players[gameState.human_player];
    const selectedActions = selection ? legalFor(selection.source, selection.color) : [];
    const selectedColor = selection ? metadata.colors[selection.color] : null;
    elements.selectedTile.hidden = !selection;
    if (selection) {
      const sourceName = selection.source === 5 ? "Center" : "Factory " + (selection.source + 1);
      const sourceCounts = selection.source === 5 ? gameState.center : gameState.factories[selection.source];
      const pickedCount = sourceCounts[selection.color];
      elements.selectedTile.innerHTML = `<span class="selected-swatch ${colorClass(selectedColor)}"></span><span><strong>${pickedCount}</strong> ${colorTitle(selectedColor)} from ${sourceName}</span>`;
    }

    const disabled = !gameState.human_turn || busy || !selection;
    const floorLegal = selectedActions.some((action) => action.destination === 5);
    const floorEnabled = !disabled && floorLegal;
    const floorCount = currentPlayer.floor_tiles.length + (currentPlayer.marker_on_floor ? 1 : 0);
    const floorButton = `<button type="button" class="destination-button floor-target ${floorEnabled ? "available" : ""}" data-destination="5" ${floorEnabled ? "" : "disabled"}><strong>Send picked tiles to floor</strong><span>${Math.min(floorCount, 7)}/7 spaces filled</span></button>`;
    elements.destinations.innerHTML = floorButton;
  }

  function renderHistory() {
    const events = (gameState.history || []).slice().reverse();
    if (!events.length) {
      elements.history.innerHTML = '<li class="history-empty">The first move is waiting.</li>';
      return;
    }
    elements.history.innerHTML = events
      .map((event) => {
        const label = event.player === gameState.human_player ? "YOU" : "BOT";
        const item = document.createElement("li");
        item.className = "history-item";
        const badge = document.createElement("span");
        badge.className = "history-player";
        badge.textContent = label;
        const message = document.createElement("span");
        message.textContent = event.message;
        item.appendChild(badge);
        item.appendChild(message);
        return item.outerHTML;
      })
      .join("");
  }

  function renderStatus() {
    elements.round.textContent = gameState.game_over ? "Game complete" : "Round " + gameState.round_number;
    elements.actionCount.textContent = gameState.total_actions + " action" + (gameState.total_actions === 1 ? "" : "s");
    elements.turn.className = "turn-banner";
    elements.gameMessage.hidden = true;
    elements.gameMessage.className = "game-message";

    if (gameState.game_over && gameState.result) {
      const winners = gameState.result.winners;
      const humanWon = winners.includes(gameState.human_player);
      const draw = winners.length === 2;
      elements.turn.textContent = draw ? "Draw" : humanWon ? "You won" : "Bot won";
      elements.turn.classList.add("finished");
      const bonusText = ` End-game bonuses: ${gameState.result.endgame_bonuses[0]}–${gameState.result.endgame_bonuses[1]}.`;
      elements.gameMessage.textContent = draw
        ? `The game is tied after the completed-row tiebreaker. Final score: ${gameState.result.final_scores[0]}–${gameState.result.final_scores[1]}.${bonusText}`
        : `${humanWon ? "Congratulations, you won." : "The bot won this game."} Final score: ${gameState.result.final_scores[0]}–${gameState.result.final_scores[1]}.${bonusText}`;
      if (!draw) elements.gameMessage.classList.add(humanWon ? "won" : "lost");
      elements.gameMessage.hidden = false;
      elements.instructions.textContent = "The final wall, scores and game result are shown above.";
      return;
    }

    if (gameState.truncated) {
      elements.turn.textContent = "Action limit reached";
      elements.turn.classList.add("stopped");
      elements.gameMessage.textContent = `This match stopped at the ${gameState.max_actions}-action safety limit. Start a new game to continue playing.`;
      elements.gameMessage.hidden = false;
      elements.instructions.textContent = "This game reached its action limit.";
      return;
    }

    if (busy || !gameState.human_turn) {
      elements.turn.textContent = "Bot is thinking";
      elements.turn.classList.add("bot-turn");
      elements.instructions.textContent = "The bot is choosing a move…";
      return;
    }
    elements.turn.textContent = "Your turn";
    elements.instructions.textContent = selection
      ? "Tap a green row on your board to place the tiles, or send them to the floor."
      : "Select a color from a factory or the center, then tap a pattern row on your board.";
  }

  function render() {
    if (!gameState || !metadata) return;
    document.body.classList.add("game-active");
    elements.gameView.hidden = false;
    renderStatus();
    renderSupply();
    renderPlayers();
    renderDestinations();
    renderHistory();
  }

  async function startGame(event) {
    event.preventDefault();
    if (!metadata || startingGame) return;
    startingGame = true;
    setError("");
    const submitButton = elements.form.querySelector("button[type='submit']");
    submitButton.disabled = true;
    submitButton.innerHTML = '<span>Starting…</span>';
    selection = null;
    try {
      const payload = await requestJson("/api/games", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          human_player: Number(elements.seat.value),
          starting_player: Number(elements.starter.value),
          bot: elements.bot.value,
        }),
      });
      gameState = payload;
      localStorage.setItem(gameStorageKey, payload.game_id);
      render();
      elements.gameView.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
      setError(error.message);
    } finally {
      startingGame = false;
      submitButton.disabled = !metadata;
      submitButton.innerHTML = '<span>Start game</span><span aria-hidden="true">↗</span>';
    }
  }

  async function playAction(destination) {
    if (!selection || !gameState || busy) return;
    const action = legalFor(selection.source, selection.color).find(
      (candidate) => candidate.destination === destination
    );
    if (!action) return;
    const previousState = gameState;
    let moveCompleted = false;
    busy = true;
    setError("");
    render();
    try {
      const postAction = () => requestJson(`/api/games/${previousState.game_id}/actions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(action),
      });
      try {
        gameState = await postAction();
      } catch (error) {
        if (!error.transient && error.status !== 404) throw error;
        const refreshedState = await requestJson(`/api/games/${previousState.game_id}`);
        if (refreshedState.total_actions > previousState.total_actions) {
          gameState = refreshedState;
        } else if (refreshedState.total_actions === previousState.total_actions) {
          gameState = await postAction();
        } else {
          throw new Error("The saved match is older than this page. Reload the page to continue from its latest saved state.");
        }
      }
      selection = null;
      localStorage.setItem(gameStorageKey, gameState.game_id);
      moveCompleted = true;
    } catch (error) {
      setError(error.message);
    } finally {
      busy = false;
      render();
      if (moveCompleted && isPhoneLayout()) {
        elements.supplyPanel.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }
  }

  async function restoreGame() {
    const gameId = localStorage.getItem(gameStorageKey);
    if (!gameId) return;
    try {
      gameState = await requestJson(`/api/games/${gameId}`);
      render();
    } catch (error) {
      if (error.status === 404) {
        localStorage.removeItem(gameStorageKey);
        setError("Your saved match could not be found. Start a new game to continue.");
      } else {
        throw new Error(`Could not reconnect to your saved game. ${error.message}`);
      }
    }
  }

  elements.form.addEventListener("submit", startGame);
  elements.factoryList.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-source]");
    if (!button || !gameState || busy) return;
    const next = { source: Number(button.dataset.source), color: Number(button.dataset.color) };
    if (selection && selection.source === next.source && selection.color === next.color) {
      selection = null;
    } else {
      selection = next;
    }
    render();
    if (selection && isPhoneLayout()) {
      elements.boardsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  });
  elements.boards.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-destination]");
    if (button && !button.disabled) playAction(Number(button.dataset.destination));
  });
  elements.destinations.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-destination]");
    if (button && !button.disabled) playAction(Number(button.dataset.destination));
  });
  elements.newGameShortcut.addEventListener("click", () => {
    elements.form.requestSubmit();
  });

  async function loadMetadata() {
    let lastError;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      try {
        return await requestJson("/api/meta");
      } catch (error) {
        lastError = error;
        if (!error.transient || attempt === 2) break;
        setConnectionStatus(`Waking game server… retry ${attempt + 1}/2`, "connecting");
        await delay(attempt === 0 ? 1500 : 3500);
      }
    }
    throw lastError;
  }

  async function initialize() {
    if (initializing) return;
    initializing = true;
    elements.retryConnection.hidden = true;
    elements.form.querySelector("button[type='submit']").disabled = true;
    elements.bot.disabled = true;
    setError("");
    setConnectionStatus("Connecting…", "connecting");
    const wakingTimer = window.setTimeout(() => {
      if (elements.recordingStatus.textContent === "Connecting…") {
        setConnectionStatus("Waking game server…", "connecting");
      }
    }, 5000);
    let metadataLoaded = false;
    try {
      metadata = await loadMetadata();
      metadataLoaded = true;
      setConnectionStatus(
        metadata.recording_enabled ? "Games saved privately" : "Game recording not configured",
        metadata.recording_enabled ? "ready" : "warning"
      );
      elements.bot.innerHTML = metadata.bots
        .map((bot) => {
          const label = bot === "checkpoint" ? "Trained checkpoint" : titleCase(bot);
          return `<option value="${bot}">${label}</option>`;
        })
        .join("");
      elements.bot.value = metadata.default_bot;
      elements.bot.disabled = false;
      await restoreGame();
    } catch (error) {
      setError(error.message);
      setConnectionStatus("Connection needs attention", "error");
      elements.retryConnection.hidden = false;
    } finally {
      if (metadataLoaded) elements.form.querySelector("button[type='submit']").disabled = false;
      window.clearTimeout(wakingTimer);
      initializing = false;
    }
  }

  elements.retryConnection.addEventListener("click", initialize);

  if (elements.historyPanel) {
    elements.historyPanel.open = !isPhoneLayout();
  }

  initialize();
})();
