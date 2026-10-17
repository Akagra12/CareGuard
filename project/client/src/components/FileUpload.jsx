import { useCallback } from 'react';
import { useDropzone } from 'react-dropzone';

export default function FileUpload({ onFile, uploading, accept = { 'application/pdf': [], 'image/*': [] } }) {
  const onDrop = useCallback((accepted) => {
    if (accepted.length > 0) onFile(accepted[0]);
  }, [onFile]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept,
    maxFiles: 1,
    disabled: uploading,
  });

  return (
    <div {...getRootProps()} className={`dropzone ${isDragActive ? 'active' : ''}`}>
      <input {...getInputProps()} />
      {uploading ? (
        <>
          <span className="dropzone-icon">⏳</span>
          <p className="dropzone-text">Extracting vitals & lab data via OCR...</p>
          <div className="spinner" style={{ margin: '12px auto 0' }} />
        </>
      ) : (
        <>
          <span className="dropzone-icon">📄</span>
          <p className="dropzone-text">
            {isDragActive
              ? <strong>Drop your report here!</strong>
              : <><strong>Upload Lab Report / Prescription</strong><br />Drag & drop or click — PDF or Image</>
            }
          </p>
          <div style={{ marginTop: 12, display: 'flex', gap: 8, justifyContent: 'center' }}>
            {['PDF', 'JPG', 'PNG', 'JPEG'].map((t) => (
              <span key={t} className="badge badge-blue">{t}</span>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
