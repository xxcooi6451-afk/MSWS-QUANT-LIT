(function() {
  'use strict';

  function toCSV(data, headers) {
    if (!data || !data.length) return '';

    var cols = headers || Object.keys(data[0]);
    var rows = [cols.join(',')];

    data.forEach(function(item) {
      var vals = cols.map(function(col) {
        var v = item[col];
        if (v === null || v === undefined) return '';
        var s = String(v);
        if (s.includes(',') || s.includes('"') || s.includes('\n')) {
          s = '"' + s.replace(/"/g, '""') + '"';
        }
        return s;
      });
      rows.push(vals.join(','));
    });

    return rows.join('\n');
  }

  function download(filename, content, mimeType) {
    var blob = new Blob([content], { type: mimeType || 'text/csv;charset=utf-8' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function exportCSV(data, filename, headers) {
    var csv = toCSV(data, headers);
    var bom = '\uFEFF';
    download(filename, bom + csv, 'text/csv;charset=utf-8');
    if (window.VibeToast) {
      window.VibeToast.success('已导出 ' + data.length + ' 条记录');
    }
  }

  function exportJSON(data, filename) {
    var json = JSON.stringify(data, null, 2);
    download(filename, json, 'application/json;charset=utf-8');
    if (window.VibeToast) {
      window.VibeToast.success('已导出 ' + data.length + ' 条记录');
    }
  }

  function tableToData(tableEl) {
    if (!tableEl) return [];
    var rows = tableEl.querySelectorAll('tbody tr');
    if (!rows.length) return [];

    var headerRow = tableEl.querySelector('thead tr');
    var headers = [];
    if (headerRow) {
      headerRow.querySelectorAll('th').forEach(function(th) {
        headers.push(th.textContent.trim());
      });
    }

    var data = [];
    rows.forEach(function(tr) {
      var cells = tr.querySelectorAll('td');
      var item = {};
      cells.forEach(function(td, i) {
        item[headers[i] || ('col_' + i)] = td.textContent.trim();
      });
      data.push(item);
    });

    return data;
  }

  window.VibeExport = {
    exportCSV: exportCSV,
    exportJSON: exportJSON,
    tableToData: tableToData,
  };
})();
