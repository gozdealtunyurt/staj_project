import React, { useState } from "react";
import { sendImage } from "../services/api";

function UploadForm({ setResult }) {
  const [file, setFile] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) return;
    const result = await sendImage(file);
    setResult(result);
  };

  return (
    <form onSubmit={handleSubmit}>
      <input type="file" onChange={(e) => setFile(e.target.files[0])} />
      <button type="submit">Gönder</button>
    </form>
  );
}

export default UploadForm;
