# Streamlit Cloud Deployment

This app is designed to be deployed on Streamlit Cloud.

## Quick Deploy to Streamlit Cloud

1. **Push to GitHub**
   - Create a new GitHub repository
   - Push all files to the repository

2. **Deploy on Streamlit Cloud**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with GitHub
   - Click "New app"
   - Select your repository and branch
   - Set main file path to `dashboard.py`
   - Click "Deploy"

## Alternative: Local Deployment

### Using Streamlit (Localhost)
```bash
pip install -r requirements.txt
streamlit run dashboard.py
```
Access at: http://localhost:8501

## Environment Variables

No API keys or environment variables needed - uses free Yahoo Finance API.

## Memory Requirements

- Minimum: 512 MB RAM
- Recommended: 1 GB+ RAM (for portfolio optimization with many random portfolios)

## Notes

- First load may be slow as data is fetched from Yahoo Finance
- Portfolio optimization with 10,000 random portfolios may take 10-30 seconds
- All data is fetched in real-time (no database required)
