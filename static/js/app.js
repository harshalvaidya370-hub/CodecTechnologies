document.addEventListener("DOMContentLoaded", () => {
  // --- Star Rating Logic ---
  const starContainers = document.querySelectorAll('.star-rating');
  
  starContainers.forEach(container => {
    const stars = container.querySelectorAll('.star');
    const movieId = container.dataset.movieId;
    
    // Hover effects
    stars.forEach(star => {
      star.addEventListener('mouseenter', () => {
        const val = parseInt(star.dataset.value);
        stars.forEach(s => {
          if (parseInt(s.dataset.value) <= val) s.classList.add('hover-active');
          else s.classList.remove('hover-active');
        });
      });
      
      star.addEventListener('mouseleave', () => {
        stars.forEach(s => s.classList.remove('hover-active'));
      });
      
      // Click to rate
      star.addEventListener('click', async () => {
        const rating = parseInt(star.dataset.value);
        
        // Optimistic UI update
        stars.forEach(s => {
          if (parseInt(s.dataset.value) <= rating) s.classList.add('star-filled');
          else s.classList.remove('star-filled');
        });
        
        container.dataset.current = rating;
        const valSpan = document.getElementById(`rating-val-${movieId}`);
        if(valSpan) valSpan.textContent = `${rating}/5`;
        
        const badge = document.getElementById(`rated-badge-${movieId}`);
        if(badge) {
          badge.textContent = `✓ Rated ${rating}/5`;
          badge.classList.remove('rated-badge-hidden');
        }

        // API Call
        try {
          const res = await fetch('/rate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ movie_id: movieId, rating: rating })
          });
          const data = await res.json();
          if (data.success) {
            showToast(`Rated ${rating} stars!`);
            updateCounters(data.total_rated);
          }
        } catch (err) {
          console.error("Error saving rating:", err);
        }
      });
    });
  });

  // --- Init CTA Progress Bar ---
  const ctaBar = document.getElementById('cta-progress-bar');
  if (ctaBar && ctaBar.dataset.width) {
    ctaBar.style.width = ctaBar.dataset.width;
  }
});

function updateCounters(total) {
  const c1 = document.getElementById('rated-count');
  const c2 = document.getElementById('rated-count-bar');
  const c3 = document.getElementById('fab-rated-count');
  const c4 = document.getElementById('hero-rated-count');
  const c5 = document.getElementById('cta-rated');
  const bar = document.getElementById('cta-progress-bar');
  const fab = document.getElementById('fab-rec');
  
  if (c1) c1.textContent = total;
  if (c2) c2.textContent = total;
  if (c3) c3.textContent = total;
  if (c4) c4.textContent = total;
  if (c5) c5.textContent = total;
  
  if (bar) {
    bar.style.width = Math.min(total * 33.33, 100) + '%';
  }
  if (fab) {
    if (total > 0) fab.classList.remove('fab-hidden');
    else fab.classList.add('fab-hidden');
  }
}

function showToast(msg) {
  const toast = document.getElementById('toast');
  const toastMsg = document.getElementById('toast-message');
  if(!toast || !toastMsg) return;
  
  toastMsg.textContent = msg;
  toast.classList.add('show');
  
  setTimeout(() => {
    toast.classList.remove('show');
  }, 3000);
}

async function clearAllRatings() {
  if(!confirm("Are you sure you want to clear all your ratings?")) return;
  try {
    await fetch('/rate/clear', { method: 'POST' });
    window.location.reload();
  } catch(e) {
    console.error(e);
  }
}
