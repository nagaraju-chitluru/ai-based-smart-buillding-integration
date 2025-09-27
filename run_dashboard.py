#!/usr/bin/env python3
"""
Run the Smart Building AI System Dashboard.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from visualization import SmartBuildingDashboard
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Run the dashboard."""
    logger.info("Starting Smart Building AI System Dashboard")
    
    try:
        # Create dashboard
        dashboard = SmartBuildingDashboard()
        
        # Run dashboard
        dashboard.run(host='127.0.0.1', port=8050, debug=True)
        
    except Exception as e:
        logger.error(f"Dashboard failed to start: {e}")
        raise


if __name__ == "__main__":
    main()
