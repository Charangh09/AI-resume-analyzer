// Simple animation for result section
window.addEventListener('DOMContentLoaded', () => {
    const result = document.querySelector('.result');
    if (result) {
        result.style.opacity = 0;
        setTimeout(() => {
            result.style.transition = 'opacity 0.8s';
            result.style.opacity = 1;
        }, 200);
    }
});
