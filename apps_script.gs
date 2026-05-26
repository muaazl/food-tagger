/**
 * PickMe SKU Tagger - Google Sheets Integration
 * 
 * Instructions:
 * 1. Open your Google Sheet.
 * 2. Go to Extensions > Apps Script.
 * 3. Delete any code and paste this script.
 * 4. Update the CONFIG section below.
 * 5. Refresh the Sheet - a new menu "SKU Tagger" will appear.
 */

const CONFIG = {
  // Replace with your ngrok URL (e.g., "https://xyz.ngrok.io")
  BASE_URL: "http://localhost:8000", 
  
  // Replace with the API Key you set in src/server.py
  API_KEY: "bismillah",
  
  // Column Names in your active SKU tab
  COLS: {
    NAME: "Name",
    DESCRIPTION: "Description",
    CATEGORY: "Category",
    ORIG_GK: "Generic Keywords",
    ORIG_BT: "Basic Type",
    ORIG_REGION: "Region",
    GK_OUT: "Suggested Generic Keywords",
    BT_OUT: "Suggested Basic Type",      
    REGION_OUT: "Suggested Region"       
  },
  
  // Sheet Names for Dictionaries
  DICTS: {
    GK: "GK",         // Generic Keywords tab
    BT: "BT",         // Basic Type tab
    REGION: "Region", // Region tab
    MAP: "BT_GK_Map"  // BT -> GK Mapping tab
  }
};

/**
 * Creates the custom menu.
 */
function onOpen() {
  const ui = SpreadsheetApp.getUi();
  ui.createMenu('SKU Tagger')
      .addItem('Run Tagging on Current Tab', 'runTagging')
      .addSeparator()
      .addItem('Setup Instructions', 'showInstructions')
      .addToUi();
}

/**
 * Main function to run the tagging.
 */
function runTagging() {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const currentSheet = ss.getActiveSheet();
  
  // We need to setup columns FIRST before reading all data, 
  // because insertColumnAfter shifts data around.
  let headers = currentSheet.getRange(1, 1, 1, currentSheet.getLastColumn()).getValues()[0];
  
  const setupColumn = (origName, suggName) => {
    let suggIdx = headers.indexOf(suggName);
    if (suggIdx !== -1) return suggIdx; // Already exists
    
    let origIdx = headers.indexOf(origName);
    if (origIdx !== -1) {
      currentSheet.insertColumnAfter(origIdx + 1); // +1 for 1-based index
      currentSheet.getRange(1, origIdx + 2).setValue(suggName);
    } else {
      let lastCol = headers.length;
      currentSheet.getRange(1, lastCol + 1).setValue(suggName);
    }
    // Re-read headers to account for shifting
    headers = currentSheet.getRange(1, 1, 1, currentSheet.getLastColumn()).getValues()[0];
    return headers.indexOf(suggName);
  };

  const gkOutIdx = setupColumn(CONFIG.COLS.ORIG_GK, CONFIG.COLS.GK_OUT);
  const btOutIdx = setupColumn(CONFIG.COLS.ORIG_BT, CONFIG.COLS.BT_OUT);
  const regionOutIdx = setupColumn(CONFIG.COLS.ORIG_REGION, CONFIG.COLS.REGION_OUT);

  // Now read the full data with the correct layout
  const data = currentSheet.getDataRange().getValues();
  
  // 1. Map Headers to indices
  const nameIdx = headers.indexOf(CONFIG.COLS.NAME);
  const descIdx = headers.indexOf(CONFIG.COLS.DESCRIPTION);
  const catIdx = headers.indexOf(CONFIG.COLS.CATEGORY);
  
  if (nameIdx === -1) {
    SpreadsheetApp.getUi().alert(`Could not find column "${CONFIG.COLS.NAME}" in the active sheet.`);
    return;
  }
  
  // 2. Collect SKUs
  const skus = [];
  for (let i = 1; i < data.length; i++) {
    skus.push({
      name: String(data[i][nameIdx] || ""),
      description: descIdx !== -1 ? String(data[i][descIdx] || "") : "",
      category: catIdx !== -1 ? String(data[i][catIdx] || "") : ""
    });
  }
  
  if (skus.length === 0) {
    SpreadsheetApp.getUi().alert("No SKU data found.");
    return;
  }

  // 3. Collect Dictionaries
  const dictGk = getSheetColumn(ss, CONFIG.DICTS.GK, 1);
  const dictBt = getSheetColumn(ss, CONFIG.DICTS.BT, 1);
  const dictRegion = getSheetColumn(ss, CONFIG.DICTS.REGION, 1);
  const btGkMap = getBtGkMap(ss, CONFIG.DICTS.MAP);

  // 4. Send to Local Server
  const payload = {
    skus: skus,
    dict_gk: dictGk,
    dict_bt: dictBt,
    dict_region: dictRegion,
    bt_gk_map: btGkMap,
    api_key: CONFIG.API_KEY
  };

  const ui = SpreadsheetApp.getUi();
  // Removed the modeless dialog as requested so it doesn't get stuck.

  try {
    const options = {
      method: 'post',
      contentType: 'application/json',
      payload: JSON.stringify(payload),
      muteHttpExceptions: true
    };
    
    const response = UrlFetchApp.fetch(`${CONFIG.BASE_URL}/tag`, options);
    const json = JSON.parse(response.getContentText());
    
    if (response.getResponseCode() !== 200) {
      throw new Error(json.detail || "Server error");
    }

    // 5. Write Results directly to active sheet
    writeResultsToActiveSheet(currentSheet, json.results, gkOutIdx, btOutIdx, regionOutIdx);
    
    ui.alert("Success! Tags applied to current sheet.");
    
  } catch (e) {
    ui.alert(`Error: ${e.message}`);
  }
}

/**
 * Helper to get a single column from a sheet as an array of strings.
 */
function getSheetColumn(ss, sheetName, colIndex) {
  const sheet = ss.getSheetByName(sheetName);
  if (!sheet) return [];
  const data = sheet.getDataRange().getValues();
  return data.map(row => String(row[colIndex-1])).filter(v => v && v !== "null");
}

/**
 * Helper to get BT->GK map as objects.
 * Supports headers like "BasicType" and "GenericKeywords"
 */
function getBtGkMap(ss, sheetName) {
  const sheet = ss.getSheetByName(sheetName);
  if (!sheet) return [];
  const data = sheet.getDataRange().getValues();
  const headers = data[0].map(h => h.toLowerCase().trim().replace(" ", ""));
  
  const btIdx = headers.indexOf("basictype");
  const gkIdx = headers.indexOf("generickeywords");
  
  if (btIdx === -1 || gkIdx === -1) return [];
  
  const results = [];
  for (let i = 1; i < data.length; i++) {
    results.push({
      "BasicType": String(data[i][btIdx]),
      "GenericKeywords": String(data[i][gkIdx])
    });
  }
  return results;
}

/**
 * Writes the results directly into the active sheet and highlights low confidence cells.
 */
function writeResultsToActiveSheet(sheet, results, gkIdx, btIdx, regionIdx) {
  // +1 because range indices in Apps Script are 1-based, but our arrays are 0-based
  // +2 because data starts on row 2 (row 1 is headers)
  
  for (let i = 0; i < results.length; i++) {
    const res = results[i];
    const rowNum = i + 2;
    
    // Generic Keywords
    const gkCell = sheet.getRange(rowNum, gkIdx + 1);
    gkCell.setValue(res.suggested_gk);
    if (res.gk_status === "LOW" || res.gk_status === "REVIEW") {
      gkCell.setBackground("#FFF2CC"); // Light yellow
    } else {
      gkCell.setBackground(null); // Clear background if good
    }
    
    // Basic Type
    const btCell = sheet.getRange(rowNum, btIdx + 1);
    btCell.setValue(res.suggested_bt);
    if (res.bt_status === "LOW" || res.bt_status === "REVIEW") {
      btCell.setBackground("#FFF2CC");
    } else {
      btCell.setBackground(null);
    }
    
    // Region
    const regionCell = sheet.getRange(rowNum, regionIdx + 1);
    regionCell.setValue(res.suggested_region);
    if (res.region_status === "LOW" || res.region_status === "REVIEW") {
      regionCell.setBackground("#FFF2CC");
    } else {
      regionCell.setBackground(null);
    }
  }
}

function showInstructions() {
  const html = `
    <h3>PickMe SKU Tagger Setup</h3>
    <ol>
      <li>Ensure <b>ngrok</b> is running: <code>ngrok http 8000</code></li>
      <li>Ensure <b>FastAPI server</b> is running: <code>python src/server.py</code></li>
      <li>Check the <b>BASE_URL</b> in this script matches your ngrok URL.</li>
      <li>Check the <b>API_KEY</b> matches the one in <code>src/server.py</code>.</li>
      <li>Make sure your Dictionary tabs (GK, BT, Region, BT_GK_Map) exist and follow the expected format.</li>
    </ol>
  `;
  const output = HtmlService.createHtmlOutput(html).setWidth(400).setHeight(300);
  SpreadsheetApp.getUi().showModalDialog(output, "Setup Instructions");
}
