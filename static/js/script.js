/**
 * Frontend logic for Mental Health Support Chatbot
 */
(function () {
  const chatBox = document.getElementById("chatBox");
  const chatForm = document.getElementById("chatForm");
  const userInput = document.getElementById("userInput");
  const sendBtn = document.getElementById("sendBtn");
  const clearBtn = document.getElementById("clearBtn");
  const typingIndicator = document.getElementById("typingIndicator");

  function formatTime(date) {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function addMessage(text, sender, time = new Date()) {
    const row = document.createElement("div");
    row.className = `message-row ${sender}`;

    const bubble = document.createElement("div");
    bubble.className = `message-bubble ${sender}`;

    const textNode = document.createElement("div");
    textNode.textContent = text;
    bubble.appendChild(textNode);

    const meta = document.createElement("div");
    meta.className = "message-meta";
    meta.textContent = formatTime(time);
    bubble.appendChild(meta);

    row.appendChild(bubble);
    chatBox.appendChild(row);
    chatBox.scrollTop = chatBox.scrollHeight;
  }

  function showWelcomeMessage() {
    const welcome =
      "Hi, I'm here to listen. You can share what's on your mind, and I'll do my best to support you.";
    addMessage(welcome, "bot", new Date());
  }

  function setTyping(isTyping) {
    if (isTyping) {
      typingIndicator.classList.remove("hidden");
    } else {
      typingIndicator.classList.add("hidden");
    }
    chatBox.scrollTop = chatBox.scrollHeight;
  }

  async function sendMessage(messageText) {
    const text = (messageText || "").trim();
    if (!text) return;

    // Add user message to UI
    addMessage(text, "user", new Date());
    userInput.value = "";
    userInput.focus();

    sendBtn.disabled = true;
    setTyping(true);

    try {
      const response = await fetch("/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ message: text }),
      });

      const data = await response.json();

      if (!response.ok) {
        const errMsg = data.error || "Something went wrong. Please try again.";
        addMessage(errMsg, "bot", new Date());
        return;
      }

      addMessage(data.response || "I'm here with you.", "bot", new Date());
    } catch (error) {
      addMessage("I couldn't reach the server. Please check your connection and try again.", "bot", new Date());
    } finally {
      setTyping(false);
      sendBtn.disabled = false;
      userInput.focus();
    }
  }

  async function clearChat() {
    try {
      const response = await fetch("/reset", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
      });

      if (!response.ok) {
        addMessage("Could not clear chat on the server, but your local view will reset.", "bot", new Date());
      }
    } catch (error) {
      // still clear UI
    }

    chatBox.innerHTML = "";
    showWelcomeMessage();
    userInput.focus();
  }

  // Submit on Enter key
  chatForm.addEventListener("submit", function (e) {
    e.preventDefault();
    sendMessage(userInput.value);
  });

  // Clear button
  clearBtn.addEventListener("click", function () {
    clearChat();
  });

  // Initial welcome
  showWelcomeMessage();
})();
