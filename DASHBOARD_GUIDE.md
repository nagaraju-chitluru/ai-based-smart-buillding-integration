# Smart Building AI System Dashboard Guide

## Overview

The Smart Building AI System Dashboard is an interactive web-based interface for monitoring and visualizing the performance of your smart building AI system. It provides real-time insights into occupancy monitoring, energy optimization, security monitoring, and the integrated system.

## Accessing the Dashboard

1. **Start the Dashboard:**
   ```bash
   cd /Users/raju/nus/CS5446/project
   python run_dashboard.py
   ```

2. **Open in Browser:**
   - Navigate to: `http://127.0.0.1:8050` or `http://localhost:8050`
   - The dashboard will load automatically

## Dashboard Features

### 1. System Selector
- **Occupancy Monitoring**: View occupancy patterns, prediction accuracy, and system status
- **Energy Optimization**: Monitor energy consumption, savings, and HVAC performance
- **Security Monitoring**: Track threat levels, security events, and access control
- **Integrated System**: Overview of all systems working together

### 2. Time Range Control
- Select date ranges for historical data analysis
- Default range: January 1-31, 2024
- Use the date picker to customize the time period

### 3. Update Frequency
- **Real-time**: Updates every 1 second
- **5 seconds**: Updates every 5 seconds (default)
- **30 seconds**: Updates every 30 seconds
- **1 minute**: Updates every 60 seconds

## Dashboard Views

### Occupancy Monitoring Dashboard
- **Key Metrics:**
  - Current Occupancy Count
  - Prediction Accuracy (85%)
  - False Positive Rate (12%)
  - System Status (ACTIVE)

- **Visualizations:**
  - Occupancy Timeline: Real-time occupancy patterns
  - Power Consumption Chart: Energy usage correlation
  - Occupancy Heatmap: Weekly occupancy patterns by hour

### Energy Optimization Dashboard
- **Key Metrics:**
  - Current Energy Consumption (125 kWh)
  - Energy Savings (18%)
  - Comfort Score (92%)
  - HVAC Status (AUTO)

- **Visualizations:**
  - Energy Consumption Chart: Real-time energy usage
  - Temperature Chart: Building temperature profile
  - Energy Efficiency Chart: Efficiency by category (HVAC, Lighting, Equipment, Other)

### Security Monitoring Dashboard
- **Key Metrics:**
  - Threat Level (LOW)
  - Threats Detected (3)
  - False Alarms (1)
  - System Status (SECURE)

- **Visualizations:**
  - Security Events Timeline: Threat level over time
  - Access Control Chart: Access patterns and violations
  - Security Timeline: Detailed security event log

### Integrated System Dashboard
- **System Overview:**
  - Overall Status (OPTIMIZED)
  - Integration Score (87%)
  - Total Savings (22%)
  - System Efficiency (94%)

- **Sub-System Status:**
  - Individual status of each component
  - Performance metrics for each system
  - Last update timestamps

- **Visualizations:**
  - Integrated Timeline: Overall system performance
  - System Correlation Chart: How systems interact
  - Performance Metrics Chart: Key performance indicators

## Interactive Features

### Real-time Updates
- The dashboard automatically refreshes based on your selected frequency
- All metrics and charts update in real-time
- System status indicators change color based on performance

### Hover Information
- Hover over charts to see detailed data points
- Tooltips show exact values and timestamps
- Interactive legends allow you to show/hide data series

### Responsive Design
- The dashboard adapts to different screen sizes
- Charts resize automatically
- Mobile-friendly interface

## Troubleshooting

### Dashboard Won't Start
1. **Check Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Check Port Availability:**
   ```bash
   lsof -i :8050
   ```
   If port 8050 is in use, kill the process or change the port in `run_dashboard.py`

3. **Check Logs:**
   - Look for error messages in the terminal
   - Common issues: missing dependencies, port conflicts

### Dashboard Loads But Shows No Data
- This is normal for the demo version
- The dashboard uses sample/synthetic data
- To connect real data, modify the data loading in `dashboard.py`

### Performance Issues
- Reduce update frequency if the dashboard is slow
- Close other browser tabs to free up memory
- Use a modern browser (Chrome, Firefox, Safari, Edge)

## Customization

### Adding Real Data
1. Modify `dashboard.py` to load your actual data
2. Update the plot generation functions in `plots.py`
3. Connect to your data sources (databases, APIs, files)

### Changing Colors and Styling
- Edit the `colors` dictionary in `plots.py`
- Modify CSS styles in `dashboard.py`
- Update the `external_stylesheets` for different themes

### Adding New Metrics
1. Add new metric cards in the dashboard layout
2. Create corresponding plot functions in `plots.py`
3. Update the callback functions to handle new data

## Technical Details

### Architecture
- **Frontend**: Dash (Plotly-based web framework)
- **Backend**: Python with pandas, numpy
- **Visualization**: Plotly charts and graphs
- **Real-time**: WebSocket connections for live updates

### File Structure
```
src/visualization/
├── dashboard.py      # Main dashboard class and layout
├── plots.py          # Plot generation functions
└── __init__.py       # Package initialization

run_dashboard.py      # Dashboard launcher script
```

### Dependencies
- `dash`: Web framework
- `plotly`: Interactive charts
- `pandas`: Data manipulation
- `numpy`: Numerical computations

## Next Steps

1. **Connect Real Data**: Replace synthetic data with actual building data
2. **Add Alerts**: Implement notification system for critical events
3. **User Authentication**: Add login system for security
4. **Historical Analysis**: Add more detailed historical data views
5. **Export Features**: Allow users to export reports and data
6. **Mobile App**: Develop mobile companion app
7. **API Integration**: Connect to building management systems

## Support

For issues or questions:
1. Check the logs in the terminal
2. Review the error messages
3. Ensure all dependencies are installed
4. Verify the dashboard is running on the correct port

The dashboard is designed to be a starting point for your smart building AI system monitoring needs. Customize it based on your specific requirements and data sources.
