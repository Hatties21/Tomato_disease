/**
 * Seed Tomato Recommendations
 * 
 * This script populates the tomato_recommendations collection with
 * recommendations for all 10 disease classes
 * 
 * Usage:
 *   node scripts/seedRecommendations.js
 */

require('dotenv').config();
const { connectDatabase, disconnectDatabase } = require('../config/database');
const TomatoRecommendation = require('../models/TomatoRecommendation');

// Recommendations data (from ML Service)
const recommendations = [
  {
    diseaseClass: 'Bacterial_Spot',
    nameVi: 'Đốm vi khuẩn',
    nameEn: 'Bacterial Spot',
    symptoms: 'Các đốm nhỏ màu nâu đen xuất hiện trên lá, thân và quả. Đốm có viền vàng xung quanh, lá bị vàng và rụng sớm. Quả có các vết lồi nhỏ màu nâu với vòng trắng xung quanh.',
    cause: 'Do vi khuẩn Xanthomonas spp. gây ra. Bệnh lây lan qua nước mưa, tưới phun, côn trùng và dụng cụ làm vườn bị nhiễm bệnh. Phát triển mạnh trong điều kiện ẩm ướt và nhiệt độ 24-30°C.',
    treatment: 'Loại bỏ và tiêu hủy các phần cây bị nhiễm bệnh. Phun thuốc chứa đồng (copper-based fungicides) như đồng oxychloride hoặc đồng hydroxide mỗi 7-10 ngày. Sử dụng kháng sinh nông nghiệp như streptomycin nếu bệnh nặng. Tránh tưới phun trên lá, chỉ tưới gốc.',
    prevention: 'Sử dụng giống kháng bệnh. Luân canh cây trồng 2-3 năm. Tránh làm việc khi cây ướt. Khử trùng dụng cụ làm vườn. Duy trì khoảng cách trồng hợp lý để thông gió tốt. Sử dụng màng phủ để tránh đất bắn lên lá.'
  },
  {
    diseaseClass: 'Early_Blight',
    nameVi: 'Bệnh héo sớm',
    nameEn: 'Early Blight',
    symptoms: 'Các đốm tròn màu nâu với vòng đồng tâm (hình bia) xuất hiện trên lá già ở phần dưới cây. Lá vàng và rụng từ dưới lên trên. Thân và quả có vết lõm màu nâu đen. Cây bị suy yếu và năng suất giảm.',
    cause: 'Do nấm Alternaria solani gây ra. Bệnh phát triển trong điều kiện ẩm ướt, nhiệt độ 24-29°C. Nấm sống sót trên tàn dư thực vật và lây lan qua gió, nước mưa, côn trùng. Cây thiếu dinh dưỡng dễ bị nhiễm bệnh.',
    treatment: 'Loại bỏ lá bị bệnh và tiêu hủy. Phun thuốc diệt nấm như chlorothalonil, mancozeb, hoặc azoxystrobin mỗi 7-14 ngày. Bón phân cân đối để tăng sức đề kháng. Cải thiện thoát nước và giảm độ ẩm xung quanh cây.',
    prevention: 'Sử dụng giống kháng bệnh. Luân canh với cây họ đậu hoặc ngũ cốc. Dọn sạch tàn dư thực vật sau thu hoạch. Tưới nhỏ giọt thay vì tưới phun. Bón phân đầy đủ, đặc biệt là kali và canxi. Trồng cây với khoảng cách hợp lý.'
  },
  {
    diseaseClass: 'Late_Blight',
    nameVi: 'Bệnh héo muộn',
    nameEn: 'Late Blight',
    symptoms: 'Các vết màu xanh xám đến nâu đen xuất hiện trên lá, lan nhanh trong điều kiện ẩm. Mặt dưới lá có lớp nấm trắng. Thân và quả có vết nâu cứng, quả thối nhanh. Cây có thể chết hoàn toàn trong vài ngày nếu không xử lý.',
    cause: 'Do nấm Phytophthora infestans gây ra. Đây là bệnh nguy hiểm nhất trên cà chua. Phát triển cực nhanh trong điều kiện mát mẻ (15-25°C), ẩm ướt và có sương. Lây lan qua gió, nước mưa với tốc độ rất nhanh.',
    treatment: 'Phun thuốc diệt nấm ngay lập tức: metalaxyl, dimethomorph, hoặc cymoxanil. Phun dự phòng mỗi 5-7 ngày trong thời tiết thuận lợi cho bệnh. Loại bỏ và tiêu hủy toàn bộ cây bị nhiễm nặng. Tránh tưới phun, chỉ tưới gốc.',
    prevention: 'Sử dụng giống kháng bệnh. Trồng ở nơi thoáng, có ánh sáng tốt. Tránh trồng gần khoai tây (cũng bị bệnh này). Phun thuốc dự phòng trước khi có bệnh trong mùa mưa. Theo dõi dự báo thời tiết và cảnh báo bệnh. Sử dụng nhà lưới hoặc nhà màng.'
  },
  {
    diseaseClass: 'Leaf_Mold',
    nameVi: 'Nấm lá',
    nameEn: 'Leaf Mold',
    symptoms: 'Các đốm vàng nhạt xuất hiện trên mặt trên lá. Mặt dưới lá có lớp nấm màu xám đến nâu nhung. Lá bị cuộn, khô và rụng. Bệnh thường bắt đầu từ lá già ở phần dưới cây và lan lên trên.',
    cause: 'Do nấm Passalora fulva (Cladosporium fulvum) gây ra. Phát triển mạnh trong điều kiện độ ẩm cao (>85%), nhiệt độ 22-24°C, thông gió kém. Thường gặp trong nhà kính và nhà lưới. Bào tử lây lan qua gió và nước.',
    treatment: 'Cải thiện thông gió bằng cách tỉa bớt lá và cành. Giảm độ ẩm không khí bằng cách tăng khoảng cách cây, sử dụng quạt. Phun thuốc diệt nấm như chlorothalonil, mancozeb, hoặc difenoconazole. Loại bỏ lá bị bệnh nặng.',
    prevention: 'Sử dụng giống kháng bệnh (có gen Cf). Trồng với khoảng cách rộng để thông gió. Kiểm soát độ ẩm trong nhà kính (<85%). Tưới vào buổi sáng để lá khô nhanh. Tỉa cành thường xuyên. Khử trùng nhà kính giữa các vụ trồng.'
  },
  {
    diseaseClass: 'Septoria_Leaf_Spot',
    nameVi: 'Đốm lá Septoria',
    nameEn: 'Septoria Leaf Spot',
    symptoms: 'Các đốm tròn nhỏ màu xám với viền đen xuất hiện trên lá. Trung tâm đốm có các chấm đen nhỏ (thể quả nấm). Lá vàng và rụng từ dưới lên trên. Cây bị yếu, quả bị cháy nắng do mất lá che phủ.',
    cause: 'Do nấm Septoria lycopersici gây ra. Bệnh phát triển trong điều kiện ẩm ướt, nhiệt độ 20-25°C. Nấm sống sót trên tàn dư thực vật và cỏ dại họ cà. Lây lan qua nước mưa bắn, tưới phun, và dụng cụ làm vườn.',
    treatment: 'Loại bỏ lá bị bệnh ở phần dưới cây. Phun thuốc diệt nấm như chlorothalonil, mancozeb, hoặc copper fungicides mỗi 7-10 ngày. Tránh tưới phun trên lá. Bón phân cân đối để tăng sức đề kháng cho cây.',
    prevention: 'Sử dụng giống kháng bệnh. Luân canh 2-3 năm với cây không họ cà. Dọn sạch tàn dư thực vật và cỏ dại. Sử dụng màng phủ để tránh đất bắn lên lá. Tưới nhỏ giọt. Trồng cây với khoảng cách đủ rộng. Đặt giàn đỡ để lá không chạm đất.'
  },
  {
    diseaseClass: 'Spider_Mites',
    nameVi: 'Nhện đỏ',
    nameEn: 'Spider Mites (Two-spotted spider mite)',
    symptoms: 'Lá có các chấm vàng nhỏ, sau đó chuyển sang màu đồng hoặc nâu. Mặt dưới lá có mạng nhện mỏng. Lá bị khô, cuộn và rụng. Cây bị suy yếu, sinh trưởng chậm, năng suất giảm. Nhện rất nhỏ, khó nhìn thấy bằng mắt thường.',
    cause: 'Do nhện đỏ hai chấm (Tetranychus urticae) gây ra. Phát triển cực nhanh trong điều kiện khô, nóng (27-32°C). Một thế hệ chỉ mất 7-10 ngày. Lây lan qua gió, côn trùng, quần áo và dụng cụ. Thường bùng phát trong mùa khô.',
    treatment: 'Phun nước mạnh lên mặt dưới lá để cuốn trôi nhện. Sử dụng thuốc trừ nhện (acaricides) như abamectin, spiromesifen, hoặc dầu neem. Phun 2-3 lần cách nhau 5-7 ngày để diệt hết các thế hệ. Luân phiên các loại thuốc để tránh kháng thuốc.',
    prevention: 'Duy trì độ ẩm cao bằng cách phun sương. Trồng cây bẫy như đậu để thu hút nhện. Bảo vệ thiên địch như bọ rùa, nhện ăn thịt. Kiểm tra thường xuyên, đặc biệt mặt dưới lá. Tránh bón quá nhiều đạm. Loại bỏ cỏ dại xung quanh vườn.'
  },
  {
    diseaseClass: 'Target_Spot',
    nameVi: 'Đốm mục tiêu',
    nameEn: 'Target Spot',
    symptoms: 'Các đốm tròn màu nâu với vòng đồng tâm rõ ràng (giống bia bắn) xuất hiện trên lá, thân và quả. Đốm có thể to đến 1cm. Lá bị vàng và rụng. Quả có vết lõm màu nâu với vòng đồng tâm, ảnh hưởng chất lượng.',
    cause: 'Do nấm Corynespora cassiicola gây ra. Bệnh phát triển trong điều kiện ẩm ướt, nhiệt độ 20-30°C. Nấm sống sót trên tàn dư thực vật và nhiều loại cây khác. Lây lan qua nước mưa, tưới phun, gió và côn trùng.',
    treatment: 'Loại bỏ và tiêu hủy lá, quả bị bệnh. Phun thuốc diệt nấm như azoxystrobin, chlorothalonil, hoặc difenoconazole mỗi 7-14 ngày. Cải thiện thoát nước và giảm độ ẩm. Tránh tưới phun trên lá, chỉ tưới gốc.',
    prevention: 'Sử dụng giống kháng bệnh nếu có. Luân canh với cây không bị bệnh này. Dọn sạch tàn dư thực vật sau thu hoạch. Trồng với khoảng cách hợp lý để thông gió. Sử dụng màng phủ. Tưới nhỏ giọt. Bón phân cân đối, tránh thừa đạm.'
  },
  {
    diseaseClass: 'Yellow_Leaf_Curl_Virus',
    nameVi: 'Virus xoăn lá vàng',
    nameEn: 'Tomato Yellow Leaf Curl Virus (TYLCV)',
    symptoms: 'Lá non bị xoăn, cuộn lên và vàng. Cây còi cọc, sinh trưởng chậm. Lá nhỏ, dày và giòn. Hoa rụng nhiều, ít đậu quả hoặc quả nhỏ. Cây bị nhiễm sớm có thể không cho quả. Đây là bệnh virus nguy hiểm nhất trên cà chua.',
    cause: 'Do virus TYLCV gây ra, lây truyền qua ruồi trắng (Bemisia tabaci). Ruồi trắng hút nhựa cây bị bệnh rồi truyền sang cây khỏe. Virus không lây qua hạt, đất hay tiếp xúc. Bệnh phát triển mạnh trong điều kiện nóng khô, thuận lợi cho ruồi trắng.',
    treatment: 'KHÔNG CÓ THUỐC chữa bệnh virus. Nhổ bỏ và tiêu hủy cây bị bệnh ngay để tránh lây lan. Kiểm soát ruồi trắng bằng thuốc trừ sâu như imidacloprid, thiamethoxam, hoặc spiromesifen. Phun thuốc định kỳ mỗi 7-10 ngày. Sử dụng bẫy dính màu vàng để bắt ruồi trắng.',
    prevention: 'Sử dụng giống kháng virus (có gen Ty). Trồng cây con khỏe mạnh, không nhiễm bệnh. Sử dụng lưới chống côn trùng (mesh 50). Loại bỏ cỏ dại là nơi ẩn náu của ruồi trắng. Trồng cây bẫy như bí đỏ xung quanh vườn. Tránh trồng cà chua quanh năm. Kiểm soát ruồi trắng từ khi cây còn nhỏ.'
  },
  {
    diseaseClass: 'Mosaic_Virus',
    nameVi: 'Virus khảm lá',
    nameEn: 'Tomato Mosaic Virus (ToMV)',
    symptoms: 'Lá có hoa văn khảm màu xanh đậm và xanh nhạt xen kẽ. Lá bị biến dạng, nhăn nheo, hẹp và nhọn. Cây còi cọc, sinh trưởng kém. Quả có vết vàng, nâu, biến dạng. Năng suất giảm 20-30%. Triệu chứng rõ nhất ở lá non.',
    cause: 'Do virus ToMV hoặc TMV (Tobacco Mosaic Virus) gây ra. Virus rất bền, sống sót lâu trên dụng cụ, quần áo, tàn dư thực vật. Lây lan qua tiếp xúc (tay, dụng cụ), hạt giống nhiễm bệnh, ít khi qua côn trùng. Người hút thuốc lá có thể truyền bệnh.',
    treatment: 'KHÔNG CÓ THUỐC chữa bệnh virus. Nhổ bỏ và tiêu hủy cây bị bệnh. Khử trùng dụng cụ làm vườn bằng cồn 70% hoặc dung dịch tẩy pha loãng 10%. Rửa tay với xà phòng trước khi chạm vào cây. Tránh hút thuốc lá khi làm vườn.',
    prevention: 'Sử dụng giống kháng virus (có gen Tm-2). Dùng hạt giống sạch bệnh hoặc xử lý hạt bằng trisodium phosphate. Khử trùng dụng cụ thường xuyên. Rửa tay trước khi làm việc. Loại bỏ cỏ dại họ cà. Luân canh 2-3 năm. Không trồng cà chua gần thuốc lá hoặc cây họ cà khác.'
  },
  {
    diseaseClass: 'Healthy',
    nameVi: 'Khỏe mạnh',
    nameEn: 'Healthy',
    symptoms: 'Cây cà chua khỏe mạnh có lá xanh đậm, không có đốm, vết hoặc biến dạng. Lá phẳng, không cuộn hay xoăn. Cây sinh trưởng tốt, thân chắc khỏe. Hoa và quả phát triển bình thường. Không có dấu hiệu sâu bệnh.',
    cause: 'Không có bệnh. Cây được chăm sóc tốt với đủ dinh dưỡng, nước, ánh sáng và không bị sâu bệnh tấn công.',
    treatment: 'Không cần xử lý. Tiếp tục duy trì chế độ chăm sóc hiện tại.',
    prevention: 'Duy trì chế độ chăm sóc tốt: tưới nước đều đặn, bón phân cân đối (N-P-K), đảm bảo ánh sáng đủ (6-8 giờ/ngày). Kiểm tra cây thường xuyên để phát hiện sớm sâu bệnh. Duy trì vệ sinh vườn, loại bỏ cỏ dại và tàn dư thực vật. Trồng với khoảng cách hợp lý. Sử dụng giống tốt, cây con khỏe mạnh. Luân canh đúng cách. Tưới nhỏ giọt thay vì tưới phun. Bón phân hữu cơ để cải thiện đất.'
  }
];

/**
 * Seed recommendations to database
 */
async function seedRecommendations() {
  try {
    console.log('================================================================================');
    console.log(' SEEDING TOMATO RECOMMENDATIONS');
    console.log('================================================================================\n');
    
    // Connect to database
    const mongoUri = process.env.MONGODB_URI || 'mongodb://localhost:27017/tomato_disease';
    await connectDatabase(mongoUri);
    
    console.log('\n📦 Clearing existing recommendations...');
    const deleteResult = await TomatoRecommendation.deleteMany({});
    console.log(`   Deleted ${deleteResult.deletedCount} existing recommendations`);
    
    console.log('\n📝 Inserting new recommendations...');
    const insertResult = await TomatoRecommendation.insertMany(recommendations);
    console.log(`   Inserted ${insertResult.length} recommendations`);
    
    console.log('\n✅ Verifying data...');
    const count = await TomatoRecommendation.countDocuments();
    console.log(`   Total recommendations in database: ${count}`);
    
    // Display summary
    console.log('\n📊 Recommendations Summary:');
    for (const rec of recommendations) {
      console.log(`   ✓ ${rec.diseaseClass.padEnd(30)} → ${rec.nameVi}`);
    }
    
    console.log('\n================================================================================');
    console.log(' ✅ SEEDING COMPLETED SUCCESSFULLY');
    console.log('================================================================================\n');
    
  } catch (error) {
    console.error('\n❌ Seeding failed:', error);
    throw error;
  } finally {
    await disconnectDatabase();
  }
}

// Run seeding if called directly
if (require.main === module) {
  seedRecommendations()
    .then(() => {
      console.log('Seeding completed. Exiting...');
      process.exit(0);
    })
    .catch((error) => {
      console.error('Seeding failed:', error);
      process.exit(1);
    });
}

module.exports = { seedRecommendations, recommendations };
