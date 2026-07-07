const statusDot = document.querySelector("#statusDot");
const statusText = document.querySelector("#statusText");
const modelName = document.querySelector("#modelName");
const deviceName = document.querySelector("#deviceName");
const messages = document.querySelector("#messages");
const chatForm = document.querySelector("#chatForm");
const promptInput = document.querySelector("#prompt");
const sendButton = document.querySelector("#sendButton");
const clearChat = document.querySelector("#clearChat");
const maxTokens = document.querySelector("#maxTokens");
const temperature = document.querySelector("#temperature");
const temperatureValue = document.querySelector("#temperatureValue");
const topP = document.querySelector("#topP");
const topPValue = document.querySelector("#topPValue");

const history = [];

function setStatus(kind, text) {
  statusDot.className = `status-dot ${kind}`;
  statusText.textContent = text;
}

function escapeHTML(value) {
  return value.replace(/[&<>"']/g, (char) => {
    const entities = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#039;",
    };
    return entities[char];
  });
}

function addMessage(role, content, usage) {
  const article = document.createElement("article");
  article.className = `message ${role}`;
  const label = role === "user" ? "You" : "AI";
  const usageHtml = usage
    ? `<div class="usage">
        <span>Prompt ${usage.prompt_tokens ?? 0}</span>
        <span>Completion ${usage.completion_tokens ?? 0}</span>
        <span>Total ${usage.total_tokens ?? 0}</span>
      </div>`
    : "";

  article.innerHTML = `
    <div class="avatar">${label}</div>
    <div class="bubble">
      <p>${escapeHTML(content)}</p>
      ${usageHtml}
    </div>
  `;
  messages.appendChild(article);
  messages.scrollTop = messages.scrollHeight;
}

function getSettings() {
  return {
    max_new_tokens: Number(maxTokens.value) || undefined,
    temperature: Number(temperature.value),
    top_p: Number(topP.value),
  };
}

async function refreshHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error("Health check failed");
    const data = await response.json();

    setStatus(data.status === "ok" ? "ok" : "", data.status === "ok" ? "API ready" : "Model loading");
    modelName.textContent = data.model || "-";
    deviceName.textContent = data.device || "-";
  } catch (error) {
    setStatus("error", "API offline");
    modelName.textContent = "-";
    deviceName.textContent = "-";
  }
}

async function sendMessage(content) {
  history.push({ role: "user", content });
  addMessage("user", content);
  sendButton.disabled = true;
  sendButton.querySelector("span").textContent = "Wait";

  try {
    const response = await fetch("/api/v1/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: history,
        ...getSettings(),
      }),
    });

    const data = await response.json();
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "Request failed";
      throw new Error(detail);
    }

    history.push({ role: "assistant", content: data.response });
    addMessage("assistant", data.response, data.usage);
  } catch (error) {
    addMessage("assistant", `Error: ${error.message}`);
  } finally {
    sendButton.disabled = false;
    sendButton.querySelector("span").textContent = "Send";
    promptInput.focus();
  }
}

temperature.addEventListener("input", () => {
  temperatureValue.textContent = temperature.value;
});

topP.addEventListener("input", () => {
  topPValue.textContent = topP.value;
});

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const content = promptInput.value.trim();
  if (!content) return;
  promptInput.value = "";
  sendMessage(content);
});

clearChat.addEventListener("click", () => {
  history.length = 0;
  messages.innerHTML = "";
  addMessage("assistant", "Chat cleared. Ask a new medical Q&A demo question.");
  promptInput.focus();
});

refreshHealth();
setInterval(refreshHealth, 10000);
