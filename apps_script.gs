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
  API_KEY: "YOUR_SECRET_API_KEY_HERE",
  
  // Column Names in your SKU tab
  COLS: {
    NAME: "Name",
    DESCRIPTION: "Description",
    CATEGORY: "Category"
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
  const data = currentSheet.getDataRange().getValues();
  const headers = data[0];
  
  // 1. Map Headers to indices
  const nameIdx = headers.indexOf(CONFIG.COLS.NAME);
  const descIdx = headers.indexOf(CONFIG.COLS.DESCRIPTION);
  const catIdx = headers.indexOf(CONFIG.COLS.CATEGORY);
  
  if (nameIdx === -1 || descIdx === -1) {
    SpreadsheetApp.getUi().alert(`Could not find columns "${CONFIG.COLS.NAME}" or "${CONFIG.COLS.DESCRIPTION}" in the active sheet.`);
    return;
  }
  
  // 2. Collect SKUs
  const skus = [];
  for (let i = 1; i < data.length; i++) {
    skus.push({
      name: String(data[i][nameIdx]),
      description: String(data[i][descIdx]),
      category: catIdx !== -1 ? String(data[i][catIdx]) : ""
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
  ui.showModelessDialog(HtmlService.createHtmlOutput("<b>Processing...</b><p>Check your local terminal for progress.</p>"), "Tagging SKUs");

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

    // 5. Write Results to New Tab
    writeResultsToNewTab(ss, currentSheet.getName(), skus, json.results);
    
    ui.alert("Success! Check the 'Tagging Results' tab.");
    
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
 */
function getBtGkMap(ss, sheetName) {
  const sheet = ss.getSheetByName(sheetName);
  if (!sheet) return [];
  const data = sheet.getDataRange().getValues();
  const headers = data[0].map(h => h.toLowerCase().trim());
  const btIdx = headers.indexOf("basictype");
  const gkIdx = headers.indexOf("generic keywords");
  
  if (btIdx === -1 || gkIdx === -1) return [];
  
  const results = [];
  for (let i = 1; i < data.length; i++) {
    results.push({
      "basictype": String(data[i][btIdx]),
      "generic keywords": String(data[i][gkIdx])
    });
  }
  return results;
}

/**
 * Writes the results to a new tab.
 */
function writeResultsToNewTab(ss, originalName, originalSkus, results) {
  const newName = `Results_${originalName}_${new Date().getTime()}`.substring(0, 30);
  let sheet = ss.insertSheet(newName);
  
  const headers = [
    "Name", "Description", 
    "Suggested GK", "GK Confidence", "GK Status",
    "Suggested BT", "BT Confidence", "BT Status",
    "Suggested Region", "Region Confidence", "Region Status"
  ];
  
  const output = [headers];
  
  for (let i = 0; i < results.length; i++) {
    const res = results[i];
    const sku = originalSkus[i];
    output.push([
      sku.name, sku.description,
      res.suggested_gk, res.gk_confidence, res.gk_status,
      res.suggested_bt, res.bt_confidence, res.bt_status,
      res.suggested_region, res.region_confidence, res.region_status
    ]);
  }
  
  sheet.getRange(1, 1, output.length, output[0].length).setValues(output);
  sheet.setFrozenRows(1);
  sheet.autoResizeColumns(1, headers.length);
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
