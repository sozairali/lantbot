# LantBot Web Application Deployment Plan

## Overview

Deploy LantBot as a simple, user-friendly web chat interface accessible via a subdomain (e.g., `lant.yourdomain.com`).

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      User Browser                        │
│                    (lant.yourdomain.com)                │
└─────────────────────┬───────────────────────────────────┘
                      │ HTTPS
                      ▼
┌─────────────────────────────────────────────────────────┐
│                   Web Server (Flask)                     │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐ │
│  │   Routes    │  │  Templates  │  │  Static Assets  │ │
│  │  /          │  │  index.html │  │  styles.css     │ │
│  │  /chat      │  │             │  │  app.js         │ │
│  └─────────────┘  └─────────────┘  └─────────────────┘ │
└─────────────────────┬───────────────────────────────────┘
                      │ API Call
                      ▼
┌─────────────────────────────────────────────────────────┐
│                    Tinker API                            │
│              (Fine-tuned LantBot Model)                  │
└─────────────────────────────────────────────────────────┘
```

## Tech Stack

| Component | Technology | Rationale |
|-----------|------------|-----------|
| Backend | Flask | Simple, lightweight, Python (matches existing code) |
| Frontend | Vanilla HTML/CSS/JS | No build step, easy to maintain |
| Styling | Tailwind CSS (CDN) | Clean UI without complexity |
| Deployment | Railway / Render / Fly.io | Easy deployment, free tier available |
| DNS | Subdomain CNAME | Point to deployment platform |

## User Interface Design

### Design Principles
- **Simple**: Single-page chat interface
- **Clean**: Minimal UI, focus on conversation
- **Responsive**: Works on mobile and desktop
- **Fast**: No unnecessary loading or animations

### Layout
```
┌─────────────────────────────────────────┐
│  LantBot - Chat with Lant Pritchett     │  ← Header
├─────────────────────────────────────────┤
│                                         │
│  [User message bubble]                  │
│                                         │
│         [Lant response bubble]          │
│                                         │
│  [User message bubble]                  │
│                                         │
│         [Lant response bubble]          │
│                                         │
├─────────────────────────────────────────┤
│  [Type your message...        ] [Send]  │  ← Input
├─────────────────────────────────────────┤
│  Disclaimer: AI simulation, not real    │  ← Footer
└─────────────────────────────────────────┘
```

### UI Elements
1. **Header**: Title, brief description
2. **Chat Area**: Scrollable message history
3. **Input Area**: Text input + send button
4. **Footer**: Disclaimer that this is an AI simulation
5. **Optional**: "New Chat" button to clear history

## Project Structure

```
web/
├── app.py                 # Flask application
├── templates/
│   └── index.html         # Main chat page
├── static/
│   ├── css/
│   │   └── styles.css     # Custom styles
│   └── js/
│       └── app.js         # Chat functionality
├── requirements.txt       # Web-specific dependencies
└── Procfile              # For deployment platforms
```

## Implementation Phases

### Phase 1: Core Backend (Day 1)

**Files to create:**
- `web/app.py` - Flask app with routes

**Endpoints:**
```python
GET  /           # Serve chat interface
POST /api/chat   # Handle chat messages
     Request:  {"message": "user input", "history": [...]}
     Response: {"response": "Lant's response"}
```

**Key functionality:**
- Load Tinker model on startup
- Handle conversation history
- Return streaming or complete responses

### Phase 2: Frontend Interface (Day 1-2)

**Files to create:**
- `web/templates/index.html` - Chat UI
- `web/static/css/styles.css` - Styling
- `web/static/js/app.js` - Chat logic

**Features:**
- Send messages on Enter key or button click
- Display chat history with distinct styling for user/Lant
- Auto-scroll to latest message
- Loading indicator while waiting for response
- Error handling for failed requests

### Phase 3: Polish & UX (Day 2)

- Add typing indicator
- Mobile responsiveness
- Rate limiting (prevent abuse)
- Error messages for users
- "About" section explaining the project

### Phase 4: Deployment (Day 3)

1. **Prepare for deployment:**
   - Create `requirements.txt` for web dependencies
   - Create `Procfile` for platform
   - Set up environment variables for Tinker API

2. **Deploy to platform (Railway recommended):**
   ```bash
   # Install Railway CLI
   npm install -g @railway/cli

   # Login and deploy
   railway login
   railway init
   railway up
   ```

3. **Configure subdomain:**
   - Get deployment URL from Railway
   - Add CNAME record in your DNS:
     ```
     lant.yourdomain.com → your-app.railway.app
     ```
   - Configure custom domain in Railway dashboard

## Security Considerations

1. **API Key Protection**: Store Tinker API key in environment variables, never in code
2. **Rate Limiting**: Implement per-IP rate limiting to prevent abuse
3. **Input Sanitization**: Sanitize user inputs before sending to model
4. **HTTPS**: Ensure deployment uses HTTPS (most platforms do by default)
5. **Disclaimer**: Clear statement that this is an AI simulation

## Environment Variables

```bash
TINKER_API_KEY=your_tinker_api_key
MODEL_PATH=tinker://...your_model_path...
FLASK_SECRET_KEY=random_secret_key
RATE_LIMIT=20  # requests per minute per IP
```

## Cost Considerations

| Service | Free Tier | Paid |
|---------|-----------|------|
| Railway | 500 hours/month | $5/month |
| Render | 750 hours/month | $7/month |
| Fly.io | 3 shared VMs | Pay as you go |
| Tinker API | Check your plan | Usage-based |

## Testing Checklist

- [ ] Chat works end-to-end locally
- [ ] Mobile layout works correctly
- [ ] Error handling shows user-friendly messages
- [ ] Rate limiting prevents abuse
- [ ] Environment variables configured correctly
- [ ] Custom domain resolves correctly
- [ ] HTTPS working
- [ ] Disclaimer clearly visible

## Future Enhancements (Post-MVP)

1. **Conversation persistence**: Save/load conversations
2. **Share functionality**: Share interesting conversations
3. **Feedback mechanism**: Thumbs up/down on responses
4. **Analytics**: Track usage patterns
5. **Suggested questions**: Help users get started

## Timeline

| Phase | Duration | Deliverable |
|-------|----------|-------------|
| Phase 1: Backend | 4-6 hours | Working API |
| Phase 2: Frontend | 4-6 hours | Chat interface |
| Phase 3: Polish | 2-4 hours | Production-ready UI |
| Phase 4: Deploy | 2-3 hours | Live on subdomain |
| **Total** | **2-3 days** | **Deployed webapp** |

## Next Steps

1. Create `web/app.py` with Flask routes
2. Create chat interface HTML/CSS/JS
3. Test locally with Tinker API
4. Deploy to Railway/Render
5. Configure subdomain DNS
