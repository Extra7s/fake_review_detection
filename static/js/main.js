document.addEventListener('DOMContentLoaded', () => {
    const predictBtn = document.getElementById('predictBtn');
    
    if (predictBtn) {
        predictBtn.addEventListener('click', async () => {
            const text = document.getElementById('reviewText').value;
            const algo = document.getElementById('algorithm').value;
            const resultBox = document.getElementById('resultBox');
            const loader = document.getElementById('loader');
            
            if (!text.trim()) {
                alert('Please enter a review text.');
                return;
            }

            // UI Reset
            resultBox.style.display = 'none';
            resultBox.className = 'result-box'; // reset classes
            loader.style.display = 'block';

            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        review: text,
                        algorithm: algo
                    })
                });

                const data = await response.json();
                
                loader.style.display = 'none';
                
                if (response.ok) {
                    resultBox.style.display = 'block';
                    document.getElementById('predictionResult').textContent = data.result;
                    document.getElementById('confidenceScore').textContent = data.confidence;
                    document.getElementById('latency').textContent = data.latency;
                    
                    if (data.result === 'Fake') {
                        resultBox.classList.add('fake');
                    } else {
                        resultBox.classList.add('genuine');
                    }
                } else {
                    alert(data.error || 'An error occurred.');
                }

            } catch (error) {
                loader.style.display = 'none';
                console.error('Error:', error);
                alert('Failed to connect to the server.');
            }
        });
    }
});
