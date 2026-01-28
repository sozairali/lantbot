/**
 * LantBot Chat Application
 */

// State
let conversationHistory = [];
let isLoading = false;

// DOM Elements
const chatMessages = document.getElementById('chat-messages');
const chatForm = document.getElementById('chat-form');
const messageInput = document.getElementById('message-input');
const sendButton = document.getElementById('send-button');
const clearButton = document.getElementById('clear-button');
const statusElement = document.getElementById('status');

/**
 * Add a message to the chat display
 */
function addMessage(content, role) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `flex ${role === 'user' ? 'justify-end' : 'justify-start'} message-enter`;

    const bubbleDiv = document.createElement('div');
    bubbleDiv.className = `rounded-lg px-4 py-3 max-w-[85%] ${
        role === 'user'
            ? 'user-message bg-blue-600 text-white'
            : 'assistant-message bg-white shadow-sm border border-gray-200'
    }`;

    const textP = document.createElement('p');
    textP.className = role === 'user' ? 'text-white' : 'text-gray-700';
    textP.textContent = content;

    bubbleDiv.appendChild(textP);
    messageDiv.appendChild(bubbleDiv);
    chatMessages.appendChild(messageDiv);

    // Scroll to bottom
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

/**
 * Add typing indicator
 */
function addTypingIndicator() {
    const indicatorDiv = document.createElement('div');
    indicatorDiv.id = 'typing-indicator';
    indicatorDiv.className = 'flex justify-start message-enter';

    indicatorDiv.innerHTML = `
        <div class="bg-white rounded-lg shadow-sm border border-gray-200 px-4 py-3">
            <div class="typing-indicator">
                <span></span>
                <span></span>
                <span></span>
            </div>
        </div>
    `;

    chatMessages.appendChild(indicatorDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

/**
 * Remove typing indicator
 */
function removeTypingIndicator() {
    const indicator = document.getElementById('typing-indicator');
    if (indicator) {
        indicator.remove();
    }
}

/**
 * Show error message
 */
function showError(message) {
    const errorDiv = document.createElement('div');
    errorDiv.className = 'flex justify-center message-enter';

    errorDiv.innerHTML = `
        <div class="error-message rounded-lg px-4 py-2 text-sm">
            ${message}
        </div>
    `;

    chatMessages.appendChild(errorDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    // Auto-remove after 5 seconds
    setTimeout(() => {
        errorDiv.remove();
    }, 5000);
}

/**
 * Set loading state
 */
function setLoading(loading) {
    isLoading = loading;
    sendButton.disabled = loading;
    messageInput.disabled = loading;

    if (loading) {
        sendButton.classList.add('loading');
        statusElement.textContent = 'Thinking...';
    } else {
        sendButton.classList.remove('loading');
        statusElement.textContent = '';
    }
}

/**
 * Send message to API
 */
async function sendMessage(message) {
    setLoading(true);
    addTypingIndicator();

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                message: message,
                history: conversationHistory
            })
        });

        const data = await response.json();

        removeTypingIndicator();

        if (!response.ok) {
            throw new Error(data.error || 'Failed to get response');
        }

        if (data.success && data.response) {
            // Add to history
            conversationHistory.push({ role: 'user', content: message });
            conversationHistory.push({ role: 'assistant', content: data.response });

            // Display response
            addMessage(data.response, 'assistant');
        } else {
            throw new Error(data.error || 'Unknown error');
        }

    } catch (error) {
        removeTypingIndicator();
        console.error('Error:', error);
        showError(error.message || 'Failed to send message. Please try again.');
    } finally {
        setLoading(false);
    }
}

/**
 * Clear conversation
 */
function clearConversation() {
    // Clear history
    conversationHistory = [];

    // Clear display (keep welcome message structure)
    chatMessages.innerHTML = `
        <div class="flex justify-start">
            <div class="bg-white rounded-lg shadow-sm border border-gray-200 px-4 py-3 max-w-[85%]">
                <p class="text-gray-700">
                    Hello! I'm an AI simulation of Lant Pritchett, a development economist.
                    Ask me about development economics, state capability, education systems,
                    or why I think RCTs are overrated.
                </p>
            </div>
        </div>
    `;

    // Notify API (optional, for session cleanup)
    fetch('/api/clear', { method: 'POST' }).catch(() => {});

    statusElement.textContent = 'Conversation cleared';
    setTimeout(() => {
        statusElement.textContent = '';
    }, 2000);
}

// Event Listeners
chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();

    const message = messageInput.value.trim();
    if (!message || isLoading) return;

    // Clear input
    messageInput.value = '';

    // Add user message to display
    addMessage(message, 'user');

    // Send to API
    await sendMessage(message);

    // Focus input
    messageInput.focus();
});

clearButton.addEventListener('click', () => {
    if (conversationHistory.length > 0) {
        clearConversation();
    }
});

// Allow Enter to send (Shift+Enter for newline if we had textarea)
messageInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        chatForm.dispatchEvent(new Event('submit'));
    }
});

// Focus input on load
window.addEventListener('load', () => {
    messageInput.focus();
});
