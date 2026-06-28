"""Frontend package.json generator"""
package_json = {
    "name": "rppg-healthcare-dashboard",
    "version": "1.0.0",
    "description": "Remote Photoplethysmography Healthcare Dashboard",
    "type": "module",
    "private": True,
    "scripts": {
        "dev": "vite",
        "build": "vite build",
        "lint": "eslint . --ext .jsx,.js,.cjs,.mjs --fix --ignore-path .gitignore",
        "preview": "vite preview"
    },
    "dependencies": {
        "react": "^18.2.0",
        "react-dom": "^18.2.0",
        "recharts": "^2.10.0",
        "axios": "^1.6.0",
        "zustand": "^4.4.0",
        "framer-motion": "^10.16.0",
        "react-router-dom": "^6.17.0"
    },
    "devDependencies": {
        "@vitejs/plugin-react": "^4.2.0",
        "vite": "^5.0.0",
        "tailwindcss": "^3.3.0",
        "postcss": "^8.4.0",
        "autoprefixer": "^10.4.0"
    }
}

import json
import sys
from pathlib import Path

if __name__ == '__main__':
    output_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('frontend/package.json')
    with open(output_path, 'w') as f:
        json.dump(package_json, f, indent=2)
    print(f"Generated {output_path}")
