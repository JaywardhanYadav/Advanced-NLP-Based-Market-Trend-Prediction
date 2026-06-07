let priceChart = null;

// Initialize or update the Chart
async function updateChart(stockSymbol) {
    const ctx = document.getElementById('priceChart').getContext('2d');
    
    // Show a loading state on the label
    const label = document.getElementById('chart-stock-label');
    label.textContent = "Loading...";

    try {
        const response = await fetch(`/api/history/${stockSymbol}`);
        if (!response.ok) throw new Error('Failed to fetch historical data');
        
        const data = await response.json();
        
        if (priceChart) {
            priceChart.destroy();
        }

        // Beautiful gradient for the line chart
        let gradient = ctx.createLinearGradient(0, 0, 0, 400);
        gradient.addColorStop(0, 'rgba(56, 189, 248, 0.5)'); // accent-solid with opacity
        gradient.addColorStop(1, 'rgba(56, 189, 248, 0.0)');

        priceChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: data.dates,
                datasets: [{
                    label: `${stockSymbol} Price`,
                    data: data.prices,
                    borderColor: '#38bdf8',
                    backgroundColor: gradient,
                    borderWidth: 2,
                    pointRadius: 0, // hide points for a cleaner look
                    pointHoverRadius: 6,
                    fill: true,
                    tension: 0.3 // smooth curves
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: {
                    mode: 'index',
                    intersect: false,
                },
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: 'rgba(15, 23, 42, 0.9)',
                        titleColor: '#94a3b8',
                        bodyColor: '#f8fafc',
                        borderColor: 'rgba(255, 255, 255, 0.1)',
                        borderWidth: 1,
                        padding: 10,
                        displayColors: false,
                        callbacks: {
                            label: function(context) {
                                return '$' + context.parsed.y.toFixed(2);
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#94a3b8', maxTicksLimit: 8 }
                    },
                    y: {
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: {
                            color: '#94a3b8',
                            callback: function(value) { return '$' + value; }
                        }
                    }
                }
            }
        });
        
        label.textContent = stockSymbol;
    } catch (error) {
        console.error("Error updating chart:", error);
        label.textContent = "Error loading data";
    }
}

// Initial Load
document.addEventListener('DOMContentLoaded', () => {
    const initialStock = document.getElementById('stock-select').value;
    updateChart(initialStock);
});

const stockNewsMap = {
    'AAPL': 'Apple just reported incredible Q4 earnings, shattering all expectations! Analysts are extremely bullish on the stock.',
    'TSLA': 'Tesla announces a major breakthrough in battery technology and record deliveries for the quarter. However, regulatory concerns loom.',
    'RELIANCE': 'Reliance Industries signs a multi-billion dollar green energy deal, signaling a strong pivot towards renewables.',
    'TCS': 'Tata Consultancy Services secures a massive cloud migration contract in Europe, boosting its quarterly revenue guidance.'
};

// Update Chart when stock selection changes
document.getElementById('stock-select').addEventListener('change', (e) => {
    const selectedStock = e.target.value;
    updateChart(selectedStock);
    
    // Update the news textarea with relevant placeholder news
    if (stockNewsMap[selectedStock]) {
        document.getElementById('news-input').value = stockNewsMap[selectedStock];
    }
});

// Analyze Button Click
document.getElementById('analyze-btn').addEventListener('click', async () => {
    const btn = document.getElementById('analyze-btn');
    const btnText = btn.querySelector('.btn-text');
    const spinner = btn.querySelector('.spinner');
    const resultsContainer = document.getElementById('results-container');
    const idleState = document.getElementById('idle-state');
    const explainContainer = document.getElementById('explain-container');
    
    const stock = document.getElementById('stock-select').value;
    const text = document.getElementById('news-input').value;
    
    if (!text.trim()) {
        alert("Please enter some financial news to analyze.");
        return;
    }
    
    // Set loading state
    btn.disabled = true;
    btnText.classList.add('hidden');
    spinner.classList.remove('hidden');
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ user_text: text, selected_stock: stock })
        });
        
        if (!response.ok) {
            throw new Error('API request failed');
        }
        
        const data = await response.json();
        
        // Update Sentiment
        const badge = document.getElementById('sentiment-badge');
        badge.textContent = data.sentiment.label;
        badge.className = 'badge ' + data.sentiment.label.toLowerCase();
        
        const sentimentIcon = document.getElementById('sentiment-icon');
        if(data.sentiment.label === 'Positive') sentimentIcon.textContent = 'trending_up';
        else if (data.sentiment.label === 'Negative') sentimentIcon.textContent = 'trending_down';
        else sentimentIcon.textContent = 'trending_flat';

        document.getElementById('sentiment-score').textContent = data.sentiment.score;
        
        // Update Trend
        const trendBadge = document.getElementById('trend-badge');
        trendBadge.textContent = data.market.trend;
        trendBadge.className = 'badge ' + (data.market.trend === "Up" ? "positive" : "negative");
        
        const trendIcon = document.getElementById('trend-icon');
        trendIcon.textContent = data.market.trend === "Up" ? 'moving' : 'show_chart';

        document.getElementById('confidence-score').textContent = (data.market.confidence * 100).toFixed(2) + '%';
        document.getElementById('latest-close').textContent = '$' + data.market.latest_close.toFixed(2);
        
        const returnEl = document.getElementById('return-1d');
        const ret1d = (data.market.return_1d * 100).toFixed(2);
        returnEl.textContent = (ret1d > 0 ? '+' : '') + ret1d + '%';
        returnEl.style.color = ret1d > 0 ? 'var(--positive)' : (ret1d < 0 ? 'var(--negative)' : 'var(--text-main)');
        
        // Update LIME HTML via iframe so inline scripts execute properly
        const limeOutput = document.getElementById('lime-output');
        limeOutput.innerHTML = ''; // Clear previous
        const iframe = document.createElement('iframe');
        iframe.style.width = '100%';
        iframe.style.height = '250px';
        iframe.style.border = 'none';
        iframe.srcdoc = data.lime_html;
        limeOutput.appendChild(iframe);
        
        // Show results panel
        idleState.classList.add('hidden');
        resultsContainer.classList.remove('hidden');
        explainContainer.classList.remove('hidden');
        
    } catch (error) {
        console.error(error);
        alert('An error occurred while analyzing the text. Check console for details.');
    } finally {
        // Reset loading state
        btn.disabled = false;
        btnText.classList.remove('hidden');
        spinner.classList.add('hidden');
    }
});
