document.addEventListener('DOMContentLoaded', () => {
  const dropZone = document.getElementById('drop-zone');
  const fileUpload = document.getElementById('file-upload');
  const analyzeBtn = document.getElementById('analyze-btn');
  
  const emptyState = document.getElementById('empty-state');
  const loader = document.getElementById('loader');
  const resultsContainer = document.getElementById('results');
  
  const scannedImage = document.getElementById('scanned-image');
  const overlayBoxes = document.getElementById('overlay-boxes');
  const findingsGrid = document.getElementById('findings-grid');

  let uploadedFileUrl = null;

  const recentScansList = document.getElementById('recent-scans-list');
  const dailyCountText = document.getElementById('daily-count-text');

  function getHistory() {
    return JSON.parse(localStorage.getItem('impacted_teeth_history')) || [];
  }

  function saveHistory(history) {
    localStorage.setItem('impacted_teeth_history', JSON.stringify(history));
  }

  function renderHistory() {
    const history = getHistory();
    recentScansList.innerHTML = '';
    
    const todayStr = new Date().toLocaleDateString();
    let todayCount = 0;

    const reversed = [...history].reverse();
    
    reversed.forEach(scan => {
      if (scan.dateStr === todayStr) {
        todayCount++;
      }
      const li = document.createElement('li');
      li.className = 'scan-item';
      li.innerHTML = `
        <i data-lucide="${scan.risk === 'high' ? 'alert-circle' : 'check-circle'}" class="scan-item-icon" style="color: ${scan.risk === 'high' ? 'var(--warning)' : 'var(--success)'}"></i>
        <div class="scan-item-info">
          <div class="scan-item-title">${scan.filename}</div>
          <div class="scan-item-date">${scan.time}</div>
        </div>
      `;
      recentScansList.appendChild(li);
    });

    dailyCountText.innerText = `${todayCount} analysis${todayCount !== 1 ? 'es' : ''} today`;
    lucide.createIcons();
  }

  // Initial render
  renderHistory();

  // Handle Drag and Drop
  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });

  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
  });

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
      handleFile(e.dataTransfer.files[0]);
    }
  });

  // Handle File Input
  fileUpload.addEventListener('change', (e) => {
    if (e.target.files.length) {
      handleFile(e.target.files[0]);
    }
  });

  function handleFile(file) {
    if (!file.type.match('image.*')) {
      alert('For this demo, please upload a JPEG or PNG image.');
      return;
    }

    uploadedFileUrl = URL.createObjectURL(file);
    dropZone.innerHTML = `
      <i data-lucide="check-circle" class="upload-icon" style="color: var(--success)"></i>
      <div>
        <strong style="color: white;">Ready to analyze:</strong><br>
        <span style="font-size: 0.8rem; color: var(--success);">${file.name}</span>
      </div>
    `;
    lucide.createIcons();
    analyzeBtn.disabled = false;
  }

  // Handle Analyze Button
  analyzeBtn.addEventListener('click', async () => {
    if (!uploadedFileUrl) return;

    // UI state transition
    emptyState.style.display = 'none';
    resultsContainer.style.display = 'none';
    loader.style.display = 'flex';
    analyzeBtn.disabled = true;
    analyzeBtn.innerHTML = '<i data-lucide="loader" class="spin"></i> Processing...';

    const fileInput = document.getElementById('file-upload');
    const file = fileInput.files[0];

    if (file) {
      const formData = new FormData();
      formData.append("file", file);
      try {
        const response = await fetch("http://localhost:8001/analyze", {
          method: "POST",
          body: formData
        });
        const data = await response.json();
        showResults(data.findings);
      } catch (err) {
        console.error("FastAPI Backend unavailable, falling back to mock data.", err);
        showResults(null);
      }
    } else {
      setTimeout(() => { showResults(null); }, 2500);
    }
  });

  function showResults(apiFindings) {
    loader.style.display = 'none';
    resultsContainer.style.display = 'flex';
    analyzeBtn.innerHTML = 'Re-Analyze Scan';
    analyzeBtn.disabled = false;

    scannedImage.src = uploadedFileUrl;
    
    // Simulate drawing bounding boxes after image loads
    scannedImage.onload = () => {
      // Clear old boxes
      overlayBoxes.innerHTML = '';
      
      // Calculate responsive box coordinates relative to image natural size vs rendered size
      // For demo, we use percentage based coordinates to scale with responsive image
      // Dynamically generate bounding boxes and multi-line labels from the actual findings
      const mockDetections = findingsData.map(finding => {
        // Simple mapping for demo coordinates
        let x = finding.id === 'Tooth 48' ? '12%' : '72%';
        let y = finding.id === 'Tooth 48' ? '50%' : '52%';
        let highlight = finding.id === 'Tooth 38';

        // Format data to match user's requested layout: "Horizontal \n class 2 \n Position A"
        let spatialStr = finding.params[0].val; 
        
        let rawClass = finding.params[1].val;
        let cNum = rawClass.includes('III') ? 3 : (rawClass.includes('II') ? 2 : 1);
        let classStr = `class ${cNum}`;
        
        let posStr = finding.params[2].val; 

        let labelHtml = `${spatialStr}<br>${classStr}<br>${posStr}`;

        return {
          id: finding.id,
          x: x, y: y,
          width: '18%', height: '25%',
          highlight: highlight,
          labelHtml: labelHtml
        };
      });

      mockDetections.forEach(det => {
        const box = document.createElement('div');
        box.className = `bounding-box ${det.highlight ? 'highlight' : ''}`;
        box.style.left = det.x;
        box.style.top = det.y;
        box.style.width = det.width;
        box.style.height = det.height;
        
        const label = document.createElement('div');
        label.className = 'box-label';
        label.innerHTML = det.labelHtml;
        label.style.textAlign = 'center';
        label.style.lineHeight = '1.3';
        
        box.appendChild(label);
        overlayBoxes.appendChild(box);
        
        // Add interactivity
        box.addEventListener('mouseenter', () => highlightCard(det.id));
        box.addEventListener('mouseleave', () => removeHighlightCard(det.id));
      });
    };

    // Populate Findings (Using classifications from the research synopsis)
    const findingsData = apiFindings || [
      {
        id: 'Tooth 48',
        confidence: '99.2%',
        params: [
          { label: 'Spatial Position (Winter\'s)', val: 'Horizontal' },
          { label: 'Pell & Gregory Class', val: 'Class II' },
          { label: 'Pell & Gregory Position', val: 'Position B' }
        ],
        severity: 'Moderate Extraction',
        status: 'value-medium-risk'
      },
      {
        id: 'Tooth 38',
        confidence: '98.7%',
        params: [
          { label: 'Spatial Position (Winter\'s)', val: 'Mesioangular' },
          { label: 'Pell & Gregory Class', val: 'Class III' },
          { label: 'Pell & Gregory Position', val: 'Position C' }
        ],
        severity: 'Complicated (IAN Risk)',
        status: 'value-high-risk'
      }
    ];

    findingsGrid.innerHTML = '';
    findingsData.forEach(finding => {
      const card = document.createElement('div');
      card.className = 'finding-card';
      card.id = `card-${finding.id.replace(' ', '')}`;
      
      let paramsHtml = finding.params.map(p => `
        <div class="detail-row">
          <span class="detail-label">${p.label}</span>
          <span class="detail-value">${p.val}</span>
        </div>
      `).join('');

      card.innerHTML = `
        <div class="finding-header">
          <div class="tooth-id">${finding.id}</div>
          <div class="confidence-badge">AI Conf: ${finding.confidence}</div>
        </div>
        <div class="finding-details">
          ${paramsHtml}
          <div class="detail-row" style="margin-top: 10px; border-top: 1px dashed rgba(255,255,255,0.1); padding-top: 10px;">
            <span class="detail-label">Surgical Complexity</span>
            <span class="detail-value ${finding.status}">${finding.severity}</span>
          </div>
        </div>
      `;
      findingsGrid.appendChild(card);
    });

    // Save to history
    const history = getHistory();
    const now = new Date();
    const currentFile = document.getElementById('file-upload').files[0];
    history.push({
      filename: currentFile ? currentFile.name : 'Analyzed Scan',
      dateStr: now.toLocaleDateString(),
      time: now.toLocaleDateString() + ', ' + now.toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'}),
      risk: findingsData.some(f => f.status === 'value-high-risk') ? 'high' : 'low'
    });
    saveHistory(history);
    renderHistory();
  }

  function highlightCard(id) {
    const cardId = `card-${id.replace(' ', '')}`;
    const card = document.getElementById(cardId);
    if (card) {
      card.style.transform = 'translateY(-5px) scale(1.02)';
      card.style.borderColor = 'var(--primary)';
      card.style.boxShadow = '0 0 20px rgba(0, 210, 255, 0.2)';
    }
  }

  function removeHighlightCard(id) {
    const cardId = `card-${id.replace(' ', '')}`;
    const card = document.getElementById(cardId);
    if (card) {
      card.style.transform = '';
      card.style.borderColor = '';
      card.style.boxShadow = '';
    }
  }

  // Handle Export PDF Button
  const exportPdfBtn = document.getElementById('export-pdf-btn');
  if (exportPdfBtn) {
    exportPdfBtn.addEventListener('click', () => {
      window.print();
    });
  }

  // Handle Download Daily Report
  const downloadReportBtn = document.getElementById('download-report-btn');
  if (downloadReportBtn) {
    downloadReportBtn.addEventListener('click', () => {
      const history = getHistory();
      const todayStr = new Date().toLocaleDateString();
      const todaysScans = history.filter(s => s.dateStr === todayStr);
      
      if (todaysScans.length === 0) {
        alert("No analyses performed today yet.");
        return;
      }
      
      const csvHeader = "Filename,Time,Risk Level\n";
      const csvRows = todaysScans.map(s => `"${s.filename}","${s.time}","${s.risk}"`).join("\n");
      const csvContent = "data:text/csv;charset=utf-8," + csvHeader + csvRows;
      
      const encodedUri = encodeURI(csvContent);
      const link = document.createElement("a");
      link.setAttribute("href", encodedUri);
      link.setAttribute("download", `daily_report_${todayStr.replace(/\//g, '-')}.csv`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    });
  }
});
