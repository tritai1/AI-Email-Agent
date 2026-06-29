from sqlalchemy import create_engine # create connect database
from sqlalchemy.orm import sessionmaker #Tạo Session để thao tác dữ liệu.
from dotenv import load_dotenv
import os

load_dotenv()

db_name = os.getenv('MYSQL_DATABASE') or os.getenv('MYSQL_DB')

DATABASE_URL = (
    f"mysql+pymysql://"
    f"{os.getenv('MYSQL_USER')}:"
    f"{os.getenv('MYSQL_PASSWORD')}@"
    f"{os.getenv('MYSQL_HOST')}:"
    f"{os.getenv('MYSQL_PORT')}/"
    f"{db_name}"
)

engine = create_engine(  #là trung tâm giao tiếp giữa Python và MySQL
    DATABASE_URL,
    pool_pre_ping=True  #SQLAlchemy sẽ kiểm tra kết nối trước khi dùng.
)

SessionLocal = sessionmaker(  
    autocommit = False,  # khong tu commit, du lieu chua luu xuong database 
    autoflush=False,  #Không tự đẩy thay đổi xuống database.
    bind=engine  #Liên kết Session với Engine.
)