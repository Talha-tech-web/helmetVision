'use strict';

const express   = require('express');
const multer    = require('multer');
const cors      = require('cors');
const path      = require('path');
const fs        = require('fs');
const { spawn } = require('child_process');
const { v4: uuidv4 } = require('uuid');

const app  = express();
const PORT = process.env.PORT || 8000;
const PYTHON_CMD = process.env.PYTHON_CMD || (process.platform === 'win32' ? 'python' : 'python3');

const VIDEO_TIMEOUT_MS = parseInt(process.env.VIDEO_TIMEOUT_MS || '1200000', 10);

const IMAGE_TIMEOUT_MS = parseInt(process.env.IMAGE_TIMEOUT_MS || '120000', 10);



const BACKEND_DIR = __dirname;
const UPLOADS_DIR = path.join(BACKEND_DIR, 'uploads');   // temp uploaded files
const OUTPUTS_DIR = path.join(BACKEND_DIR, 'outputs');   // processed result files
const MODEL_DIR   = path.join(BACKEND_DIR, '..', 'model'); // best.pt + my_script.py
const SCRIPT_PATH = path.join(MODEL_DIR, 'my_script.py');

[UPLOADS_DIR, OUTPUTS_DIR].forEach(folder => {
  if (!fs.existsSync(folder)) fs.mkdirSync(folder, { recursive: true });
});



// Allow the browser to talk to this server
app.use(cors({
  origin: '*',
  methods: ['GET', 'POST', 'OPTIONS'],
  allowedHeaders: ['Content-Type'],
  exposedHeaders: ['X-Helmet-Count'],
}));

app.use(express.json({ limit: '10mb' }));

app.use((_req, res, next) => {
  res.setTimeout(1500000, () => {
    if (!res.headersSent) {
      res.status(503).json({ error: 'Request timed out. The video may be too long or large.' });
    }
  });
  next();
});

// Serve frontend files (HTML, CSS, JS) from the frontend folder
app.use(express.static(path.join(BACKEND_DIR, '..', 'frontend')));

// Serve processed output files at /outputs/filename
app.use('/outputs', express.static(OUTPUTS_DIR));



// Save uploaded files with a unique random name to avoid conflicts
const storage = multer.diskStorage({
  destination: (_req, _file, cb) => cb(null, UPLOADS_DIR),
  filename:    (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase();
    cb(null, `${uuidv4()}${ext}`);
  },
});

// Only allow image file types
const imageFilter = (_req, file, cb) => {
  const validExtensions = /\.(jpeg|jpg|png|webp|bmp|gif)$/i;
  const hasValidExt  = validExtensions.test(file.originalname);
  const hasValidMime = file.mimetype.startsWith('image/');
  const isBlob       = file.mimetype === 'application/octet-stream'; // webcam blob

  if (hasValidExt || hasValidMime || isBlob) {
    cb(null, true);
  } else {
    cb(new Error(`Invalid image type: ${file.mimetype}. Please upload JPG, PNG, WEBP, or BMP.`), false);
  }
};

// Only allow video file types
const videoFilter = (_req, file, cb) => {
  const validExtensions = /\.(mp4|avi|mov|mkv|webm|flv|wmv)$/i;
  const hasValidExt  = validExtensions.test(file.originalname);
  const hasValidMime = file.mimetype.startsWith('video/') ||
                       file.mimetype === 'application/octet-stream';

  if (hasValidExt || hasValidMime) {
    cb(null, true);
  } else {
    cb(new Error(`Invalid video type: ${file.mimetype}. Please upload MP4, AVI, MOV, MKV, or WEBM.`), false);
  }
};

// Upload handlers with file size limits
const uploadImage = multer({ storage, fileFilter: imageFilter, limits: { fileSize: 50  * 1024 * 1024 } }); // 50 MB
const uploadVideo = multer({ storage, fileFilter: videoFilter, limits: { fileSize: 500 * 1024 * 1024 } }); // 500 MB
const uploadFrame = multer({ storage,                          limits: { fileSize: 10  * 1024 * 1024 } }); // 10 MB



/**
 * Calls the Python detection script and waits for it to finish.
 *
 * @param {string} inputPath   - full path to the uploaded file
 * @param {string} outputPath  - full path where the result should be saved
 * @param {string} mode        - "image", "video", or "frame"
 * @param {number} timeoutMs   - how long to wait before killing Python (ms)
 */
function runPython(inputPath, outputPath, mode = 'image', timeoutMs = IMAGE_TIMEOUT_MS) {
  return new Promise((resolve, reject) => {
    const args = [SCRIPT_PATH, inputPath, outputPath, mode];

    console.log(`\n[Python] Running detection (mode: ${mode})`);
    console.log(`[Python] Command: ${PYTHON_CMD} ${args.join(' ')}`);
    console.log(`[Python] Timeout: ${timeoutMs / 1000}s\n`);

    const proc = spawn(PYTHON_CMD, args, {
      cwd: MODEL_DIR,   // run from model dir so relative paths work
      env: { ...process.env },
    });

    let stdout = '';
    let stderr = '';
    let killed = false;

    // Kill Python if it runs too long
    const killTimer = setTimeout(() => {
      killed = true;
      proc.kill('SIGTERM');
      reject(new Error(
        `Python process timed out after ${timeoutMs / 1000}s. ` +
        'The video may be too long. Try a shorter clip.'
      ));
    }, timeoutMs);

    proc.stdout.on('data', chunk => {
      const text = chunk.toString();
      stdout += text;
      // Stream progress to console in real time
      process.stdout.write(`[Python] ${text}`);
    });

    proc.stderr.on('data', chunk => {
      const text = chunk.toString();
      stderr += text;
      process.stderr.write(`[Python ERR] ${text}`);
    });

    proc.on('close', exitCode => {
      clearTimeout(killTimer);
      if (killed) return; // already rejected above

      console.log(`\n[Python] Finished with exit code: ${exitCode}`);

      if (exitCode === 0) {
        let helmetCount = 0;
        const match = stdout.match(/\[HELMET_COUNT\]\s+(\d+)/);
        if (match) {
          helmetCount = parseInt(match[1], 10);
        }
        console.log(`[Python] Helmet count parsed: ${helmetCount}`);
        resolve({ stdout, stderr, helmetCount });
      } else {
        // Extract the last meaningful error line from stderr
        const errLines = stderr.trim().split('\n').filter(l => l.trim());
        const lastErr  = errLines[errLines.length - 1] || '(no error output)';
        reject(new Error(
          `Detection failed (exit code ${exitCode}). ` +
          `Reason: ${lastErr}`
        ));
      }
    });

    proc.on('error', err => {
      clearTimeout(killTimer);
      reject(new Error(
        `Could not start Python ("${PYTHON_CMD}"). ` +
        `Make sure Python is installed and on PATH.\nDetails: ${err.message}`
      ));
    });
  });
}



// Safely delete a file (won't crash if the file doesn't exist)
function deleteFile(filePath) {
  try {
    if (filePath && fs.existsSync(filePath)) fs.unlinkSync(filePath);
  } catch (err) {
    console.warn(`[Cleanup] Could not delete ${filePath}: ${err.message}`);
  }
}

// Send a clean JSON error if headers haven't been sent yet
function sendError(res, status, message) {
  if (!res.headersSent) {
    res.status(status).json({ error: message });
  }
}



/**
 * GET /health
 * A simple check the frontend uses to see if the backend is alive.
 * Also checks if the AI model file exists.
 */
app.get('/health', (_req, res) => {
  const modelExists = fs.existsSync(path.join(MODEL_DIR, 'best.pt'));
  const scriptExists = fs.existsSync(SCRIPT_PATH);
  res.json({
    status:        'ok',
    server:        'Helmet Detection Backend',
    model_ready:   modelExists,
    script_ready:  scriptExists,
    python_cmd:    PYTHON_CMD,
    timestamp:     new Date().toISOString(),
  });
});


/**
 * POST /upload-image  (also available as /detect/image)
 * Accepts an image file, runs YOLOv8 detection, returns the result image.
 */
async function handleImageDetection(req, res) {
  if (!req.file) {
    return sendError(res, 400, 'No image uploaded. Send the file in a field called "file".');
  }

  const inputPath  = req.file.path;
  const ext        = path.extname(inputPath) || '.jpg';
  const outputName = `result_${uuidv4()}${ext}`;
  const outputPath = path.join(OUTPUTS_DIR, outputName);

  try {
    const pyResult = await runPython(inputPath, outputPath, 'image', IMAGE_TIMEOUT_MS);

    if (!fs.existsSync(outputPath)) {
      throw new Error('Detection ran but no output file was created. Check Python logs.');
    }

    res.setHeader('X-Helmet-Count', pyResult.helmetCount || 0);
    res.setHeader('Content-Type', 'image/jpeg');
    res.setHeader('Content-Disposition', `inline; filename="${outputName}"`);
    const imgStream = fs.createReadStream(outputPath);
    imgStream.on('error', function(e) { if (!res.headersSent) sendError(res, 500, 'Failed to stream image.'); });
    imgStream.on('close', function() { deleteFile(inputPath); });
    imgStream.pipe(res);


  } catch (err) {
    deleteFile(inputPath);
    deleteFile(outputPath);
    console.error('[Image Detection Error]', err.message);
    sendError(res, 500, err.message);
  }
}

app.post('/upload-image', uploadImage.single('file'), handleImageDetection);
app.post('/detect/image', uploadImage.single('file'), handleImageDetection);


/**
 * POST /upload-video  (also available as /detect/video)
 * Accepts a video file, runs YOLOv8 detection on every frame, returns the result video.
 */
async function handleVideoDetection(req, res) {
  if (!req.file) {
    return sendError(res, 400, 'No video uploaded. Send the file in a field called "file".');
  }

  const inputPath  = req.file.path;
  const outputName = `result_${uuidv4()}.mp4`;
  const outputPath = path.join(OUTPUTS_DIR, outputName);

  console.log(`[Video] Received: ${req.file.originalname} (${(req.file.size / 1024 / 1024).toFixed(1)} MB)`);

  try {
    // Use VIDEO_TIMEOUT_MS â€” video processing is much slower than images
    const pyResult = await runPython(inputPath, outputPath, 'video', VIDEO_TIMEOUT_MS);

    if (!fs.existsSync(outputPath)) {
      throw new Error('Detection ran but no output video was created. Check Python logs.');
    }

    const stat = fs.statSync(outputPath);
    console.log(`[Video] Output ready: ${(stat.size / 1024 / 1024).toFixed(1)} MB â†’ ${outputName}`);

    res.setHeader('X-Helmet-Count', pyResult.helmetCount || 0);
    res.setHeader('Content-Type', 'video/mp4');
    res.setHeader('Content-Disposition', `inline; filename="${outputName}"`);
    res.setHeader('Content-Length', stat.size);
    res.setHeader('Accept-Ranges', 'bytes');

    // Use ReadStream to avoid Windows path bug with res.sendFile
    const vidStream = fs.createReadStream(outputPath);
    vidStream.on('error', function(streamErr) {
      console.error('[Video] Stream error:', streamErr.message);
      if (!res.headersSent) sendError(res, 500, 'Failed to stream result video.');
    });
    vidStream.on('close', function() {
      deleteFile(inputPath);
      setTimeout(function() { deleteFile(outputPath); }, 300000);
    });
    vidStream.pipe(res);

  } catch (err) {
    deleteFile(inputPath);
    deleteFile(outputPath);
    console.error('[Video Detection Error]', err.message);
    sendError(res, 500, err.message);
  }
}

app.post('/upload-video', uploadVideo.single('file'), handleVideoDetection);
app.post('/detect/video', uploadVideo.single('file'), handleVideoDetection);


/**
 * POST /detect/frame
 */
app.post('/detect/frame', uploadFrame.single('file'), async (req, res) => {
  if (!req.file) {
    return sendError(res, 400, 'No frame uploaded. Send the file in a field called "file".');
  }

  // Make sure the file has a .jpg extension so OpenCV can read it
  let inputPath = req.file.path;
  if (!inputPath.endsWith('.jpg') && !inputPath.endsWith('.jpeg')) {
    const newPath = inputPath + '.jpg';
    fs.renameSync(inputPath, newPath);
    inputPath = newPath;
  }

  const outputName = `frame_result_${uuidv4()}.jpg`;
  const outputPath = path.join(OUTPUTS_DIR, outputName);

  try {
    const pyResult = await runPython(inputPath, outputPath, 'frame', IMAGE_TIMEOUT_MS);

    if (!fs.existsSync(outputPath)) {
      throw new Error('Detection ran but no frame result was created.');
    }

    res.setHeader('X-Helmet-Count', pyResult.helmetCount || 0);
    res.setHeader('Content-Type', 'image/jpeg');
    res.setHeader('Content-Disposition', `inline; filename="${outputName}"`);
    const frameStream = fs.createReadStream(outputPath);
    frameStream.on('error', function(e) { if (!res.headersSent) sendError(res, 500, 'Failed to stream frame.'); });
    frameStream.on('close', function() {
      deleteFile(inputPath);
      setTimeout(function() { deleteFile(outputPath); }, 120000);
    });
    frameStream.pipe(res);

  } catch (err) {
    deleteFile(inputPath);
    deleteFile(outputPath);
    console.error('[Frame Detection Error]', err.message);
    sendError(res, 500, err.message);
  }
});



app.use((err, _req, res, _next) => {
  console.error('[Server Error]', err.message);

  if (err.code === 'LIMIT_FILE_SIZE') {
    return sendError(res, 413, 'File is too large. Max: 50MB for images, 500MB for videos.');
  }

  if (err.code === 'LIMIT_UNEXPECTED_FILE') {
    return sendError(res, 400, 'Unexpected file field. Use the field name "file".');
  }

  sendError(res, 400, err.message || 'An unknown error occurred.');
});



const server = app.listen(PORT, () => {
  console.log('');
  console.log('Helmet Detection Backend running powered By Talha');
  console.log('â•‘    Helmet Detection ” Backend       Talha  ‘');
  console.log(`â•‘    http://127.0.0.1:${PORT}         Talha  ‘`);
  console.log('Helmet Detection Backend running powered By Talha');
  console.log('');
  console.log(`  Python  â†’ ${PYTHON_CMD}`);
  console.log(`  Script  â†’ ${SCRIPT_PATH}`);
  console.log(`  Model   â†’ ${path.join(MODEL_DIR, 'best.pt')}`);
  console.log(`  Uploads â†’ ${UPLOADS_DIR}`);
  console.log(`  Outputs â†’ ${OUTPUTS_DIR}`);
  console.log('');
  console.log(`  Image timeout â†’ ${IMAGE_TIMEOUT_MS / 1000}s`);
  console.log(`  Video timeout â†’ ${VIDEO_TIMEOUT_MS / 1000}s`);
  console.log('');

  // Warn the user if the required files are missing
  if (!fs.existsSync(SCRIPT_PATH))                      console.warn('  âš   WARNING: my_script.py not found in model folder!');
  if (!fs.existsSync(path.join(MODEL_DIR, 'best.pt'))) console.warn('  âš   WARNING: best.pt not found in model folder!');
});

// Increase keep-alive and headers timeout to match our video processing time
server.keepAliveTimeout = 1500000;   // 25 minutes
server.headersTimeout   = 1500000;   // 25 minutes

module.exports = app;

