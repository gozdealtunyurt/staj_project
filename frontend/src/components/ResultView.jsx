import React from "react";

function ResultView({ result }) {
  if (!result) return null;

  return (
    <div>
      <h3>Sonuçlar:</h3>
      <p>Dice: {result.dice}</p>
      <p>IoU: {result.iou}</p>
      <img src={`http://localhost:5000/${result.mask}`} alt="mask" />
      <img src={`http://localhost:5000/${result.overlay}`} alt="overlay" />
    </div>
  );
}

export default ResultView;
