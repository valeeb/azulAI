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
  };

  let metadata = null;
  let gameState = null;
  let selection = null;
  let busy = false;

  function colorClass(color) {
    return "tile-" + color;
  }

  function colorTitle(color) {
    return color.charAt(0).toUpperCase() + color.slice(1);
  }

  async function requestJson(path, options) {
    const response = await fetch(`${apiBase}${path}`, options || {});
    let payload;
    try {
      payload = await response.json();
    } catch (error) {
      throw new Error("The game server did not return JSON. It may be waking up; wait a moment and retry.");
    }
    if (!response.ok) {
      const error = new Error(payload.error || "The request could not be completed.");
      error.status = response.status;
      throw error;
    }
    return payload;
  }

  function setError(message) {
    elements.setupError.textContent = message || "";
    elements.setupError.hidden = !message;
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

  function renderPatternLines(player) {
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
        return `<div class="pattern-row"><span class="line-label">${rowIndex + 1}</span><div class="line-slots">${slots.join("")}</div></div>`;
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
        return `<article class="${classes.join(" ")}"><div class="player-card-heading"><div class="player-label">Player ${player.index + 1}<span class="player-role">${role}${starter}</span></div><div class="player-score">${player.score}<small>pts</small></div></div><div class="board-main"><div><p class="board-subtitle">Wall</p>${renderWall(player)}</div><div><p class="board-subtitle">Pattern lines</p><div class="line-list">${renderPatternLines(player)}</div></div></div>${renderFloor(player)}</article>`;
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
    const lineButtons = currentPlayer.pattern_lines
      .map((line, rowIndex) => {
        const legal = selectedActions.some((action) => action.destination === rowIndex);
        const enabled = !disabled && legal;
        return `<button type="button" class="destination-button ${enabled ? "available" : ""}" data-destination="${rowIndex}" ${enabled ? "" : "disabled"}><strong>Line ${rowIndex + 1}</strong><span>${line.tiles.length}/${line.capacity}</span></button>`;
      })
      .join("");
    const floorLegal = selectedActions.some((action) => action.destination === 5);
    const floorEnabled = !disabled && floorLegal;
    const floorCount = currentPlayer.floor_tiles.length + (currentPlayer.marker_on_floor ? 1 : 0);
    const floorButton = `<button type="button" class="destination-button floor-target ${floorEnabled ? "available" : ""}" data-destination="5" ${floorEnabled ? "" : "disabled"}><strong>Send to floor</strong><span>${Math.min(floorCount, 7)}/7 spaces filled</span></button>`;
    elements.destinations.innerHTML = lineButtons + floorButton;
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
      ? "Choose a legal pattern line or send the picked tiles to the floor."
      : "Select a color from a factory or the center, then choose where to place it.";
  }

  function render() {
    if (!gameState || !metadata) return;
    elements.gameView.hidden = false;
    renderStatus();
    renderSupply();
    renderPlayers();
    renderDestinations();
    renderHistory();
  }

  async function startGame(event) {
    event.preventDefault();
    setError("");
    const submitButton = elements.form.querySelector("button[type='submit']");
    submitButton.disabled = true;
    submitButton.textContent = "Starting…";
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
      submitButton.disabled = false;
      submitButton.innerHTML = '<span>Start game</span><span aria-hidden="true">↗</span>';
    }
  }

  async function playAction(destination) {
    if (!selection || !gameState || busy) return;
    const action = legalFor(selection.source, selection.color).find(
      (candidate) => candidate.destination === destination
    );
    if (!action) return;
    busy = true;
    render();
    try {
      gameState = await requestJson(`/api/games/${gameState.game_id}/actions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(action),
      });
      selection = null;
      localStorage.setItem(gameStorageKey, gameState.game_id);
    } catch (error) {
      setError(error.message);
    } finally {
      busy = false;
      render();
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
      } else {
        setError(`Could not reconnect to your saved game. ${error.message}`);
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
  });
  elements.destinations.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-destination]");
    if (button && !button.disabled) playAction(Number(button.dataset.destination));
  });
  elements.newGameShortcut.addEventListener("click", () => {
    elements.form.requestSubmit();
  });

  async function initialize() {
    try {
      metadata = await requestJson("/api/meta");
      elements.recordingStatus.textContent = metadata.recording_enabled
        ? "Games saved privately"
        : "Game recording not configured";
      elements.recordingStatus.classList.toggle("recording-disabled", !metadata.recording_enabled);
      elements.bot.innerHTML = metadata.bots
        .map((bot) => {
          const label = bot === "checkpoint" ? "Trained checkpoint" : titleCase(bot);
          return `<option value="${bot}">${label}</option>`;
        })
        .join("");
      elements.bot.value = metadata.default_bot;
      await restoreGame();
    } catch (error) {
      setError(error.message);
    }
  }

  initialize();
})();
